use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config, HiddenAct, DTYPE};
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use surrealdb::Surreal;
use tokenizers::Tokenizer;

#[allow(dead_code)]
#[derive(Debug, Serialize, Deserialize)]
struct CodeSnippet {
    path: String,
    content: String,
    chunk_idx: usize,
}

pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl Embedder {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        let mut config = Config::default();
        config.hidden_size = 384;
        config.num_hidden_layers = 6;
        config.num_attention_heads = 12;
        config.intermediate_size = 1536;
        config.hidden_act = HiddenAct::Gelu;

        let tokenizer = Tokenizer::from_file("tokenizer.json")
            .map_err(|e| anyhow!("Tokenizer-Fehler: {}", e))?;

        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&["model.safetensors"], DTYPE, &device)? };
        let model = BertModel::load(vb, &config)?;

        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.tokenizer.encode(text, true).map_err(|e| anyhow!(e))?;
        let token_ids = Tensor::new(tokens.get_ids(), &self.device)?.unsqueeze(0)?;
        let token_type_ids = token_ids.zeros_like()?;
        let embeddings = self.model.forward(&token_ids, &token_type_ids, None)?;
        let (_n_batch, n_tokens, _hidden_size) = embeddings.dims3()?;
        let mean_embedding = (embeddings.sum(1)? / (n_tokens as f64))?;
        Ok(mean_embedding.get(0)?.to_vec1::<f32>()?)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Chunk {
    text: String,
    start_line: usize,
    end_line: usize,
}

fn chunk_with_lines(text: &str, size: usize, overlap: usize) -> Vec<Chunk> {
    let lines: Vec<&str> = text.lines().collect();
    let mut chunks = Vec::new();
    let mut current_line = 0;

    while current_line < lines.len() {
        let mut current_chunk_text = String::new();
        let start_line = current_line + 1; // 1-basiert für Menschen

        let mut line_count = 0;
        while current_line < lines.len() && current_chunk_text.len() < size {
            current_chunk_text.push_str(lines[current_line]);
            current_chunk_text.push('\n');
            current_line += 1;
            line_count += 1;
        }

        chunks.push(Chunk {
            text: current_chunk_text,
            start_line,
            end_line: current_line,
        });

        // Überlappung: Gehe ein paar Zeilen zurück für den Kontext
        if current_line < lines.len() {
            let actual_overlap = line_count.min(overlap);
            current_line -= actual_overlap;
        }
    }
    chunks
}

async fn ask_ollama(context: &str, query: &str) -> Result<String> {
    let client = reqwest::Client::new();

    // Der System-Prompt setzt den Rahmen
    let system_instructions = "You are a Senior Software Architect. You are provided with source code from a local project. Respond precisely, technically correctly, and strictly adhere ONLY to the provided code. If the answer cannot be found within the code, state that clearly. Always provide code examples in Markdown blocks.";

    let full_prompt = format!(
        "{}\n\nKONTEXT AUS DER CODEBASE:\n{}\n\nBENUTZERFRAGE: {}",
        system_instructions, context, query
    );

    let res = client
        .post("http://localhost:11434/api/generate")
        .json(&serde_json::json!({
            "model": "llama3", // Probiere hier auch "deepseek-coder" oder "mistral"
            "prompt": full_prompt,
            "stream": false,
            "options": {
                "temperature": 0.2, // Niedrige Temperatur = weniger Fantasie, mehr Fakten
                "num_ctx": 4096     // Größeres Kontextfenster für mehr Code-Snippets
            }
        }))
        .send()
        .await?
        .json::<serde_json::Value>()
        .await?;

    Ok(res["response"].as_str().unwrap_or("Fehler").to_string())
}

fn chunk_text(text: &str, size: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let end = (i + size).min(chars.len());
        chunks.push(chars[i..end].iter().collect());
        if end == chars.len() {
            break;
        }
        i += size - overlap;
    }
    chunks
}

fn slugify(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli_args: Vec<String> = std::env::args().collect();
    // Wir suchen das erste Argument, das kein Flag (--) ist
    let target_path_str = cli_args
        .iter()
        .skip(1)
        .find(|arg| !arg.starts_with("--"))
        .map(|s| s.as_str())
        .unwrap_or(".");

    let target_path = Path::new(target_path_str);

    // Prüfen, ob der Pfad existiert, bevor wir weitermachen
    if !target_path.exists() {
        return Err(anyhow!("Der Pfad '{}' existiert nicht!", target_path_str));
    }

    // Slug-Generierung
    let raw_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("default");
    let project_slug = slugify(raw_name);

    println!("🚀 Projekt: {} (Slug: {})", target_path_str, project_slug);
    let db = Surreal::new::<surrealdb::engine::remote::ws::Ws>("127.0.0.1:8000").await?;
    db.signin(surrealdb::opt::auth::Root {
        username: "root",
        password: "root",
    })
    .await?;
    db.use_ns("rag").use_db(&project_slug).await?;

    let embedder = Embedder::new()?;

    if cli_args.contains(&"--ingest".to_string()) {
        println!("🚀 Indiziere Projekt...");
        db.query("DELETE snippets").await?.check()?;
        db.query("
            DEFINE TABLE OVERWRITE snippets SCHEMAFULL;
            DEFINE FIELD OVERWRITE path ON snippets TYPE string;
            DEFINE FIELD OVERWRITE content ON snippets TYPE string;
            DEFINE FIELD OVERWRITE embedding ON snippets TYPE array<float, 384>;
            DEFINE FIELD OVERWRITE start_line ON snippets TYPE int;
            DEFINE FIELD OVERWRITE end_line ON snippets TYPE int;
            DEFINE INDEX OVERWRITE idx_vector ON snippets FIELDS embedding MTREE DIMENSION 384 DISTANCE COSINE;
        ").await?.check()?;

        for result in WalkBuilder::new(&target_path).build() {
            let entry = result?;
            let path = entry.path();

            if path.is_file() {
                // Wir speichern den relativen Pfad zum Projekt-Root für bessere Lesbarkeit
                let display_path = path
                    .strip_prefix(&target_path)
                    .unwrap_or(path)
                    .to_string_lossy();

                if let Ok(content) = fs::read_to_string(path) {
                    println!("  📄 Indiziere: {}", display_path);

                    let chunks = chunk_with_lines(&content, 800, 3); // 3 Zeilen Überlappung
                    for chunk in chunks {
                        let vector = embedder.encode(&chunk.text)?;
                        db.query(
                            "CREATE snippets SET 
        path = $path, 
        content = $content, 
        start_line = $sl, 
        end_line = $el, 
        embedding = $v",
                        )
                        .bind(("path", display_path.to_string()))
                        .bind(("content", chunk.text))
                        .bind(("sl", chunk.start_line))
                        .bind(("el", chunk.end_line))
                        .bind(("v", vector))
                        .await?
                        .check()?;
                    }
                }
            }
        }
        println!("✅ Indizierung für {} abgeschlossen.", project_slug);
    }

    loop {
        print!("\nFrage > ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let query = input.trim();
        if query == "exit" {
            break;
        }

        let query_vector = embedder.encode(query)?;
        let mut response = db
            .query("SELECT path, content FROM snippets WHERE embedding <|5|> $search")
            .bind(("search", query_vector))
            .await?;

        let results: Vec<serde_json::Value> = response.take(0)?;
        let context = results
            .iter()
            .map(|r| format!("Datei {}: {}", r["path"], r["content"]))
            .collect::<Vec<_>>()
            .join("\n\n");

        // In deinem loop {} Block:
        let context = results
            .iter()
            .map(|r| format!("Datei {}: {}", r["path"], r["content"]))
            .collect::<Vec<_>>()
            .join("\n\n");

        // Jetzt rufen wir die Funktion mit zwei Argumenten auf:
        println!("🤖 KI denkt nach...");
        match ask_ollama(&context, query).await {
            Ok(antwort) => println!("\n💡 ASSISTENT:\n{}", antwort),
            Err(e) => println!("\n❌ Fehler bei Ollama: {}", e),
        }
    }
    Ok(())
}
