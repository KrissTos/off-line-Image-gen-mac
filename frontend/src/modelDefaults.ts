// Per-model generation defaults, taken from each model's Hugging Face card.

export function guidanceForModel(model: string): number {
  // Z-Image, FLUX.2-klein and LTX-Video 0.9.8 distilled are guidance-distilled —
  // guidance_scale is fixed at the pipeline (1.0 for LTX, ignored for the rest).
  // Full-precision non-distilled models added in the future should return a real value.
  if (model.includes('LTX-Video')) return 1.0
  return 0
}

export function stepsForModel(model: string): number {
  if (model.includes('Z-Image')) return 9    // card: num_inference_steps=9 (8 DiT forwards)
  if (model.includes('LTX-Video')) return 25 // ignored by the backend (fixed distilled timesteps)
  return 4                                   // FLUX.2-klein 4B/9B: step-distilled to 4 steps (card)
}
