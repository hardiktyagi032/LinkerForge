export interface DesktopRuntimeStatus {
  desktop: boolean
  gpuAvailable: boolean
  gpus: string[]
  colabfoldAvailable: boolean
  colabfoldPath: string | null
  jobsDirectory: string
  message: string
}

export interface ColabFoldJob {
  id: string
  candidateId: string
  status: 'queued' | 'running' | 'complete' | 'failed'
  sequenceLength: number
  sequenceSha256: string
  createdUnixSeconds: number
  outputDirectory: string
  selectedPdb: string | null
  message: string
  logTail: string
}

export interface PredictionRequest {
  candidateId: string
  domainA: string
  linker: string
  domainB: string
}

export function isDesktopRuntime(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window
}

async function desktopInvoke<T>(command: string, arguments_: Record<string, unknown> = {}): Promise<T> {
  if (!isDesktopRuntime()) throw new Error('This action is available in the LinkerForge desktop app.')
  const { invoke } = await import('@tauri-apps/api/core')
  return invoke<T>(command, arguments_)
}

export async function getDesktopRuntimeStatus(): Promise<DesktopRuntimeStatus> {
  if (!isDesktopRuntime()) {
    return {
      desktop: false,
      gpuAvailable: false,
      gpus: [],
      colabfoldAvailable: false,
      colabfoldPath: null,
      jobsDirectory: '',
      message: 'Browser preview: local GPU execution is available only in the Tauri desktop app.',
    }
  }
  return desktopInvoke<DesktopRuntimeStatus>('runtime_status')
}

export function startColabFoldJob(request: PredictionRequest): Promise<ColabFoldJob> {
  return desktopInvoke<ColabFoldJob>('start_colabfold_job', { request })
}

export function getColabFoldJob(jobId: string): Promise<ColabFoldJob> {
  return desktopInvoke<ColabFoldJob>('get_colabfold_job', { jobId })
}

export function readPredictionPdb(jobId: string): Promise<string> {
  return desktopInvoke<string>('read_prediction_pdb', { jobId })
}

