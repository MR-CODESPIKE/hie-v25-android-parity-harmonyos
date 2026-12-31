import nativeHie from 'libentry.so';
import fs from '@ohos.file.fs';

export interface CropResult { label: string; score: number; index: number }
export class NativeHie {
  private crop: Object | null = null;
  private asr: Object | null = null;
  private tts: Object | null = null;
  private llm: Object | null = null;
  private root: string = '';
  version(): string { return nativeHie.version(); }
  private exists(path: string): boolean { try { fs.accessSync(path); return true; } catch (_) { return false; } }
  async openModels(root: string): Promise<string[]> {
    this.root = root; const missing: string[] = [];
    const cropPath = `${root}/crop.hie`; const asrPath = `${root}/asr.hpk`; const vocab = `${root}/asr_vocab.txt`;
    const ttsDir = `${root}/tts`; const llmPath = `${root}/llm.hpk`; const tokPath = `${root}/llm_tok.txt`;
    if (this.exists(cropPath)) { try { this.crop = nativeHie.cropOpen(cropPath, 2); } catch (_) { missing.push('crop model failed to load'); } } else missing.push('crop.hie missing');
    if (this.exists(asrPath) && this.exists(vocab)) { try { this.asr = nativeHie.asrOpen(asrPath, vocab, 2); } catch (_) { missing.push('ASR model failed to load'); } } else missing.push('ASR model/vocabulary missing');
    if (this.exists(`${ttsDir}/tts.cfg`)) { try { this.tts = nativeHie.ttsOpen(ttsDir, 2); } catch (_) { missing.push('Hausa TTS model failed to load'); } } else missing.push('TTS model files missing');
    if (this.exists(llmPath) && this.exists(tokPath)) { try { this.llm = nativeHie.llmOpen(llmPath, tokPath, 2); } catch (_) { missing.push('LLM model failed to load'); } } else missing.push('LLM model/tokenizer missing (optional)');
    return missing;
  }
  classify(rgb: Uint8Array, width: number, height: number): CropResult {
    if (this.crop === null) throw new Error('Crop model is not loaded. Install crop.hie in the models directory.');
    const scores: number[] = nativeHie.cropClassify(this.crop, rgb, width, height);
    if (scores.length === 0) throw new Error(nativeHie.lastError());
    let best = 0; for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    return { label: nativeHie.cropLabel(this.crop, best), score: scores[best], index: best };
  }
  transcribe(pcm: Int16Array): string { if (this.asr === null) throw new Error('ASR model is not loaded'); return nativeHie.asrTranscribe(this.asr, pcm); }
  synthesize(text: string, speaker: number): Int16Array { if (this.tts === null) throw new Error('Hausa TTS model is not loaded'); return nativeHie.ttsSynthesize(this.tts, text, speaker, 3); }
  async transcribeAsync(pcm: Int16Array): Promise<string> { if (this.asr === null) throw new Error('ASR model is not loaded'); return nativeHie.asrTranscribeAsync(this.asr, pcm); }
  hasLlm(): boolean { return this.llm !== null; }
  async generateAsync(system: string, user: string): Promise<string> { if (this.llm === null) throw new Error('LLM model is not loaded'); return nativeHie.llmGenerateAsync(this.llm, system, user); }
  sampleRate(): number { return nativeHie.ttsSampleRate(); }
  generate(system: string, user: string): string { if (this.llm === null) throw new Error('LLM model is not loaded'); return nativeHie.llmGenerate(this.llm, system, user); }
}
export const HIE_NATIVE = new NativeHie();
