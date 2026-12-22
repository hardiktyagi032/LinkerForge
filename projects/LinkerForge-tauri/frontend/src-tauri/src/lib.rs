use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    env,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager, State};
use uuid::Uuid;

const CANONICAL_AMINO_ACIDS: &str = "ACDEFGHIKLMNPQRSTVWY";
const MAX_DOMAIN_LENGTH: usize = 1_000;
const MAX_FUSION_LENGTH: usize = 2_100;

#[derive(Default)]
struct JobState {
    jobs: Arc<Mutex<HashMap<String, PredictionJob>>>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct RuntimeStatus {
    desktop: bool,
    gpu_available: bool,
    gpus: Vec<String>,
    colabfold_available: bool,
    colabfold_path: Option<String>,
    jobs_directory: String,
    message: String,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PredictionRequest {
    candidate_id: String,
    domain_a: String,
    linker: String,
    domain_b: String,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PredictionJob {
    id: String,
    candidate_id: String,
    status: String,
    sequence_length: usize,
    sequence_sha256: String,
    created_unix_seconds: u64,
    output_directory: String,
    selected_pdb: Option<String>,
    message: String,
    log_tail: String,
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn sha256_text(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

fn normalize_sequence(raw: &str, label: &str, maximum: usize) -> Result<String, String> {
    let sequence: String = raw
        .lines()
        .filter(|line| !line.trim_start().starts_with('>'))
        .flat_map(|line| line.chars())
        .filter(|character| !character.is_whitespace())
        .map(|character| character.to_ascii_uppercase())
        .collect();
    if sequence.is_empty() {
        return Err(format!("{label} needs an amino-acid sequence."));
    }
    if sequence.len() > maximum {
        return Err(format!(
            "{label} exceeds the {maximum}-residue local limit."
        ));
    }
    if let Some(invalid) = sequence
        .chars()
        .find(|character| !CANONICAL_AMINO_ACIDS.contains(*character))
    {
        return Err(format!("{label} contains unsupported residue '{invalid}'."));
    }
    Ok(sequence)
}

fn find_executable(name: &str) -> Option<PathBuf> {
    if let Ok(configured) = env::var("LINKERFORGE_COLABFOLD") {
        let path = PathBuf::from(configured);
        if path.is_file() {
            return Some(path);
        }
    }
    let locator = if cfg!(windows) { "where.exe" } else { "which" };
    let output = Command::new(locator).arg(name).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(PathBuf::from)
}

fn detect_gpus() -> Vec<String> {
    Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn jobs_root(app: &AppHandle) -> Result<PathBuf, String> {
    let root = app
        .path()
        .app_local_data_dir()
        .map_err(|error| format!("Could not resolve local application data: {error}"))?
        .join("jobs");
    fs::create_dir_all(&root)
        .map_err(|error| format!("Could not create the local jobs directory: {error}"))?;
    Ok(root)
}

#[tauri::command]
fn runtime_status(app: AppHandle) -> Result<RuntimeStatus, String> {
    let gpus = detect_gpus();
    let colabfold = find_executable("colabfold_batch");
    let message = match (gpus.is_empty(), colabfold.is_some()) {
        (false, true) => "Local NVIDIA GPU and ColabFold executable detected. Predictions remain computational, not experimental validation.",
        (false, false) => "NVIDIA GPU detected. Install LocalColabFold separately, then expose colabfold_batch on PATH or set LINKERFORGE_COLABFOLD to a trusted wrapper executable.",
        (true, true) => "ColabFold was found, but no NVIDIA GPU was reported by nvidia-smi. GPU execution is unavailable.",
        (true, false) => "The desktop shell is ready, but neither an NVIDIA GPU nor ColabFold was detected.",
    };
    Ok(RuntimeStatus {
        desktop: true,
        gpu_available: !gpus.is_empty(),
        gpus,
        colabfold_available: colabfold.is_some(),
        colabfold_path: colabfold.map(|path| path.display().to_string()),
        jobs_directory: jobs_root(&app)?.display().to_string(),
        message: message.to_string(),
    })
}

fn write_manifest(
    job_dir: &Path,
    job: &PredictionJob,
    executable: Option<&Path>,
) -> Result<(), String> {
    let manifest = json!({
        "schema_version": "0.1.0",
        "run_id": job.id,
        "candidate_id": job.candidate_id,
        "status": job.status,
        "sequence_length": job.sequence_length,
        "sequence_sha256": job.sequence_sha256,
        "created_unix_seconds": job.created_unix_seconds,
        "predictor": "ColabFold/AlphaFold2 full-fusion structure prediction",
        "predictor_executable": executable.map(|path| path.display().to_string()),
        "selected_pdb": job.selected_pdb,
        "evidence_quality": "predicted_unvalidated",
        "claim": "Predicted structure; not molecular dynamics and not experimental validation.",
        "message": job.message,
    });
    let bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| format!("Could not serialize the run manifest: {error}"))?;
    fs::write(job_dir.join("run_manifest.json"), bytes)
        .map_err(|error| format!("Could not write the run manifest: {error}"))
}

fn update_job(
    jobs: &Arc<Mutex<HashMap<String, PredictionJob>>>,
    id: &str,
    status: &str,
    message: String,
    selected_pdb: Option<PathBuf>,
) {
    if let Ok(mut map) = jobs.lock() {
        if let Some(job) = map.get_mut(id) {
            job.status = status.to_string();
            job.message = message;
            job.selected_pdb = selected_pdb.map(|path| path.display().to_string());
        }
    }
}

fn collect_files_with_extension(root: &Path, extension: &str, output: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_with_extension(&path, extension, output);
        } else if path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case(extension))
        {
            output.push(path);
        }
    }
}

fn amino_acid(residue: &str) -> Option<char> {
    match residue {
        "ALA" => Some('A'),
        "ARG" => Some('R'),
        "ASN" => Some('N'),
        "ASP" => Some('D'),
        "CYS" => Some('C'),
        "GLU" => Some('E'),
        "GLN" => Some('Q'),
        "GLY" => Some('G'),
        "HIS" => Some('H'),
        "ILE" => Some('I'),
        "LEU" => Some('L'),
        "LYS" => Some('K'),
        "MET" => Some('M'),
        "PHE" => Some('F'),
        "PRO" => Some('P'),
        "SER" => Some('S'),
        "THR" => Some('T'),
        "TRP" => Some('W'),
        "TYR" => Some('Y'),
        "VAL" => Some('V'),
        _ => None,
    }
}

fn pdb_ca_sequence(path: &Path) -> Result<String, String> {
    let content = fs::read_to_string(path)
        .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
    let mut sequence = String::new();
    let mut chains = HashSet::new();
    let mut residues = HashSet::new();
    let mut numbers = Vec::new();
    for line in content.lines() {
        let bytes = line.as_bytes();
        if bytes.len() < 27 || &bytes[0..6] != b"ATOM  " {
            continue;
        }
        let atom = String::from_utf8_lossy(&bytes[12..16]);
        if atom.trim() != "CA" {
            continue;
        }
        let chain = bytes[21] as char;
        let residue_number = String::from_utf8_lossy(&bytes[22..27]).trim().to_string();
        let key = format!("{chain}:{residue_number}");
        if !residues.insert(key) {
            continue;
        }
        let residue = String::from_utf8_lossy(&bytes[17..20]);
        let aa = amino_acid(residue.trim())
            .ok_or_else(|| format!("Unknown residue {} in {}", residue.trim(), path.display()))?;
        let number = residue_number
            .parse::<usize>()
            .map_err(|_| format!("Invalid residue number in {}", path.display()))?;
        chains.insert(chain);
        numbers.push(number);
        sequence.push(aa);
    }
    if chains.len() != 1 || sequence.is_empty() {
        return Err("Prediction must contain one full-fusion chain with C-alpha atoms.".into());
    }
    if numbers
        .iter()
        .enumerate()
        .any(|(index, number)| *number != index + 1)
    {
        return Err("Predicted PDB residues must be numbered consecutively from 1.".into());
    }
    Ok(sequence)
}

fn tail(path: &Path, maximum: usize) -> String {
    let mut content = String::new();
    if File::open(path)
        .and_then(|mut file| file.read_to_string(&mut content))
        .is_err()
    {
        return String::new();
    }
    if content.len() <= maximum {
        return content;
    }
    content[content.len() - maximum..].to_string()
}

#[tauri::command]
fn start_colabfold_job(
    app: AppHandle,
    state: State<'_, JobState>,
    request: PredictionRequest,
) -> Result<PredictionJob, String> {
    let domain_a = normalize_sequence(&request.domain_a, "Domain A", MAX_DOMAIN_LENGTH)?;
    let linker = normalize_sequence(&request.linker, "Linker", 100)?;
    let domain_b = normalize_sequence(&request.domain_b, "Domain B", MAX_DOMAIN_LENGTH)?;
    let fusion = format!("{domain_a}{linker}{domain_b}");
    if fusion.len() > MAX_FUSION_LENGTH {
        return Err(format!(
            "The complete fusion exceeds {MAX_FUSION_LENGTH} residues."
        ));
    }
    if detect_gpus().is_empty() {
        return Err(
            "No NVIDIA GPU was reported by nvidia-smi; the GPU job was not started.".into(),
        );
    }
    let executable = find_executable("colabfold_batch").ok_or_else(|| {
        "ColabFold is not installed. Install LocalColabFold separately and expose colabfold_batch on PATH, or configure a trusted LINKERFORGE_COLABFOLD wrapper.".to_string()
    })?;
    let job_id = format!("lf-{}", Uuid::new_v4());
    let job_dir = jobs_root(&app)?.join(&job_id);
    let prediction_dir = job_dir.join("prediction");
    fs::create_dir_all(&prediction_dir)
        .map_err(|error| format!("Could not create the prediction directory: {error}"))?;
    let fasta_path = job_dir.join("fusion.fasta");
    fs::write(
        &fasta_path,
        format!(">linkerforge_{}\n{}\n", request.candidate_id, fusion),
    )
    .map_err(|error| format!("Could not write the full-fusion FASTA: {error}"))?;
    let log_path = job_dir.join("colabfold.log");
    let job = PredictionJob {
        id: job_id.clone(),
        candidate_id: request.candidate_id,
        status: "queued".into(),
        sequence_length: fusion.len(),
        sequence_sha256: sha256_text(&fusion),
        created_unix_seconds: unix_seconds(),
        output_directory: job_dir.display().to_string(),
        selected_pdb: None,
        message: "Validated full-fusion FASTA created; waiting for local ColabFold.".into(),
        log_tail: String::new(),
    };
    write_manifest(&job_dir, &job, Some(&executable))?;
    state
        .jobs
        .lock()
        .map_err(|_| "Could not lock the local job registry.".to_string())?
        .insert(job_id.clone(), job.clone());

    let jobs = state.jobs.clone();
    thread::spawn(move || {
        update_job(
            &jobs,
            &job_id,
            "running",
            "ColabFold is predicting the complete fusion.".into(),
            None,
        );
        let result = (|| -> Result<PathBuf, String> {
            let stdout = File::create(&log_path)
                .map_err(|error| format!("Could not create the ColabFold log: {error}"))?;
            let stderr = stdout
                .try_clone()
                .map_err(|error| format!("Could not open the ColabFold log stream: {error}"))?;
            let status = Command::new(&executable)
                .arg(&fasta_path)
                .arg(&prediction_dir)
                .stdout(Stdio::from(stdout))
                .stderr(Stdio::from(stderr))
                .status()
                .map_err(|error| format!("Could not start ColabFold: {error}"))?;
            if !status.success() {
                return Err(format!(
                    "ColabFold exited with {status}; inspect colabfold.log."
                ));
            }
            let mut pdbs = Vec::new();
            collect_files_with_extension(&prediction_dir, "pdb", &mut pdbs);
            pdbs.sort_by_key(|path| {
                (
                    !path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or_default()
                        .contains("rank_001"),
                    path.clone(),
                )
            });
            pdbs.into_iter()
                .find(|path| pdb_ca_sequence(path).is_ok_and(|observed| observed == fusion))
                .ok_or_else(|| "No sequence-matched single-chain PDB was produced.".to_string())
        })();
        match result {
            Ok(path) => update_job(
                &jobs,
                &job_id,
                "complete",
                "Sequence-matched full-fusion PDB is ready for the viewer.".into(),
                Some(path),
            ),
            Err(error) => update_job(&jobs, &job_id, "failed", error, None),
        }
        if let Ok(map) = jobs.lock() {
            if let Some(job) = map.get(&job_id) {
                let _ = write_manifest(&job_dir, job, Some(&executable));
            }
        }
    });
    Ok(job)
}

#[tauri::command]
fn get_colabfold_job(state: State<'_, JobState>, job_id: String) -> Result<PredictionJob, String> {
    let mut job = state
        .jobs
        .lock()
        .map_err(|_| "Could not lock the local job registry.".to_string())?
        .get(&job_id)
        .cloned()
        .ok_or_else(|| "Unknown prediction job.".to_string())?;
    job.log_tail = tail(
        &PathBuf::from(&job.output_directory).join("colabfold.log"),
        8_000,
    );
    Ok(job)
}

#[tauri::command]
fn read_prediction_pdb(state: State<'_, JobState>, job_id: String) -> Result<String, String> {
    let job = state
        .jobs
        .lock()
        .map_err(|_| "Could not lock the local job registry.".to_string())?
        .get(&job_id)
        .cloned()
        .ok_or_else(|| "Unknown prediction job.".to_string())?;
    if job.status != "complete" {
        return Err("Prediction is not complete.".into());
    }
    let path = job
        .selected_pdb
        .map(PathBuf::from)
        .ok_or_else(|| "Completed job has no selected PDB.".to_string())?;
    let job_dir = PathBuf::from(&job.output_directory)
        .canonicalize()
        .map_err(|error| format!("Could not resolve the job directory: {error}"))?;
    let resolved = path
        .canonicalize()
        .map_err(|error| format!("Could not resolve the selected PDB: {error}"))?;
    if !resolved.starts_with(&job_dir) {
        return Err("The selected PDB is outside the local job directory.".into());
    }
    fs::read_to_string(resolved)
        .map_err(|error| format!("Could not read the selected PDB: {error}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(JobState::default())
        .invoke_handler(tauri::generate_handler![
            runtime_status,
            start_colabfold_job,
            get_colabfold_job,
            read_prediction_pdb
        ])
        .run(tauri::generate_context!())
        .expect("error while running LinkerForge desktop");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_fasta_input() {
        assert_eq!(
            normalize_sequence(">domain\nacde fg\n", "Domain", 20).unwrap(),
            "ACDEFG"
        );
    }

    #[test]
    fn rejects_noncanonical_residues() {
        assert!(normalize_sequence("ACDX", "Domain", 20).is_err());
    }
}
