// ── Domain types ──────────────────────────────────────────────────────────────

export interface LoraSlot {
  path:        string   // absolute path on server (inside lora_uploads/)
  strength:    number   // 0–2
  name?:       string   // filename label (for sidecar JSON readability)
  model_type?: string   // 'flux' | 'zimage' | 'unsupported' | 'unknown'
}

export interface AppStatus {
  model:              string | null
  device:             string | null
  loaded:             boolean
  busy:               boolean
  vram_gb:            number
  total_vram_gb?:     number   // GPU-usable memory ceiling — drives the "Recommended" model tag
  is_batch_running?:  boolean
}

/** A ref slot as recorded in the run folder (sent with every generate). */
export interface SlotRecord { imageId: string; maskId: string | null; strength: number; prompt?: string }

export interface GenerateParams {
  prompt:             string
  height:             number
  width:              number
  steps:              number
  seed:               number
  guidance:           number
  device:             string
  model_choice:       string
  model_source:       string
  input_image_ids:    string[]
  mask_image_id:      string | null
  lora_files:         LoraSlot[]
  img_strength:       number
  repeat_count:       number
  auto_save:          boolean
  output_dir:         string
  upscale_enabled:    boolean
  upscale_model_path: string
  num_frames:         number
  fps:                number
  fast_preview:       boolean
  mask_mode:          string
  outpaint_align:     string
  depth_model_repo:   string
  ref_slots?:         SlotRecord[]
}

/** One reference-image slot — image + optional per-slot mask, labeled #1/#2/… */
export interface RefImageSlot {
  slotId:   number        // 1-based display label
  imageId:  string        // temp upload id
  imageUrl: string        // preview URL (/api/temp/…)
  maskId:   string | null // temp upload id for mask
  maskUrl:  string | null // preview URL for mask
  strength: number        // per-slot inpaint strength (0–1); also drives img_strength for slot #1
  prompt?:  string        // Iterate Masks: this slot's own pass prompt (blank = main prompt)
  w?:       number        // natural image width (populated on thumbnail load)
  h?:       number        // natural image height
  keepSize?: boolean      // restored with its saved output size → skip auto-size
}

export type SSEEvent =
  | { type: 'progress';       message: string; step?: number; total?: number }
  | { type: 'image';          url: string; info?: string; path?: string }
  | { type: 'video';          url: string; path?: string }
  | { type: 'done' }
  | { type: 'error';          message: string }
  | { type: 'batch_progress'; current: number; total: number; filename: string }

export interface OutputItem {
  name:               string
  url:                string
  mtime:              number
  kind:               'image' | 'video'
  run?:               string
  file?:              string
  /** All fields below come from the run's workflow.json */
  prompt?:            string
  model_choice?:      string
  model_source?:      string
  width?:             number
  height?:            number
  steps?:             number
  guidance?:          number
  seed?:              number | null
  img_strength?:      number
  mask_mode?:         string
  outpaint_align?:    string
  lora_files?:        LoraSlot[]
  repeat_count?:      number
  upscale_enabled?:   boolean
  upscale_model_path?: string
  num_frames?:        number
  fps?:               number
  fast_preview?:      boolean
  device?:            string
}

export interface Workflow {
  name: string
}
