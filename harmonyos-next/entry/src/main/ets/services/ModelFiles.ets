import { common } from '@kit.AbilityKit';
import fs from '@ohos.file.fs';

const FILES: string[] = ['crop.hie', 'asr.hpk', 'asr_vocab.txt', 'tts/tts.cfg', 'tts/acoustic_encoder.hpk',
  'tts/acoustic_decoder.hpk', 'tts/vocoder.hpk', 'llm.hpk', 'llm_tok.txt'];

async function copyOne(context: common.UIAbilityContext, name: string, dest: string): Promise<void> {
  const raw = await context.resourceManager.getRawFd(`models/${name}`);
  const out = fs.openSync(dest, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
  try {
    const buf = new ArrayBuffer(1024 * 1024);
    let done = 0;
    while (done < raw.length) {
      const n = await fs.read(raw.fd, buf, { offset: raw.offset + done, length: Math.min(buf.byteLength, raw.length - done) });
      if (n <= 0) throw new Error(`short read on ${name}`);
      await fs.write(out.fd, buf, { offset: done, length: n });
      done += n;
    }
  } finally {
    fs.closeSync(out);
    await context.resourceManager.closeRawFd(`models/${name}`);
  }
}

/** Copies the bundled models into private storage on first start and after an update. */
export async function installModels(context: common.UIAbilityContext): Promise<string> {
  const root = context.filesDir + '/models';
  if (!fs.accessSync(root)) fs.mkdirSync(root);
  if (!fs.accessSync(root + '/tts')) fs.mkdirSync(root + '/tts');
  const stamp = context.applicationInfo.name + ':' +
    (await context.resourceManager.getRawFileContent('models/SHA256SUMS')).join(',');
  const marker = context.filesDir + '/models.ok';
  if (fs.accessSync(marker) && fs.readTextSync(marker) === stamp) return root;
  for (const name of FILES) await copyOne(context, name, `${root}/${name}`);
  const m = fs.openSync(marker, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
  fs.writeSync(m.fd, stamp);
  fs.closeSync(m);
  return root;
}
