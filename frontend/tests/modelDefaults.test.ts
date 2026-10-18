import { test } from 'node:test'
import assert from 'node:assert/strict'
import { stepsForModel, guidanceForModel } from '../src/modelDefaults.ts'

// Values from the Hugging Face model cards: FLUX.2-klein 4B/9B are step-distilled to 4 steps;
// Z-Image-Turbo uses num_inference_steps=9 (8 DiT forwards), guidance 0.
const KLEIN_9B = 'FLUX.2-klein-9B (4bit SDNQ - Higher Quality)'
const KLEIN_4B = 'FLUX.2-klein-4B (4bit SDNQ - Low VRAM)'
const KLEIN_4B_INT8 = 'FLUX.2-klein-4B (Int8)'
const ZIMAGE = 'Z-Image Turbo (Quantized - Fast)'
const ZIMAGE_FULL = 'Z-Image Turbo (Full - LoRA support)'
const LTX = 'LTX-Video  (txt2video · img2video with ref)'

test('klein models default to the 4 steps of their model card', () => {
  for (const m of [KLEIN_9B, KLEIN_4B, KLEIN_4B_INT8]) assert.equal(stepsForModel(m), 4, m)
})

test('Z-Image Turbo defaults to the 9 steps of its model card', () => {
  assert.equal(stepsForModel(ZIMAGE), 9)
  assert.equal(stepsForModel(ZIMAGE_FULL), 9)
})

test('LTX keeps its slider value (the backend ignores it, fixed timesteps)', () => {
  assert.equal(stepsForModel(LTX), 25)
})

test('guidance: 1.0 for LTX, 0 for the guidance-distilled image models', () => {
  assert.equal(guidanceForModel(LTX), 1.0)
  for (const m of [KLEIN_9B, KLEIN_4B, ZIMAGE, ZIMAGE_FULL]) assert.equal(guidanceForModel(m), 0, m)
})
