import { retrieve, fallback, CropDoc } from '../services/CropKnowledge';
import { HIE_NATIVE } from '../services/NativeHie';
import { chooseAndClassifyLeaf } from '../services/PhotoClassifier';
import { recordForAsr, playPcm16 } from '../services/AudioIO';

interface ChatMessage {
  id: number;
  fromUser: boolean;
  text: string;
}

@Entry
@Component
struct Index {
  @State private question: string = '';
  @State private messages: ChatMessage[] = [
    { id: 1, fromUser: false, text: 'Sannu! I am HIE, your crop assistant. Send a question about banana, cassava, maize, rice or tomato leaves.\n\nSannu! Ni ne HIE, mataimakinka kan noma. Ka tambayi tambaya game da ganyen ayaba, rogo, masara, shinkafa ko tumatir.' }
  ];
  @State private selectedVoice: number = 2;
  @State private readAloud: boolean = false;
  @State private status: string = 'Offline bilingual crop knowledge ready · 17 classes';
  @State private modelStatus: string = 'Native inference models not loaded';
  @State private busy: boolean = false;
  private nextId: number = 2;
  aboutToAppear(): void {
    const root = getContext(this).filesDir + '/models';
    HIE_NATIVE.openModels(root).then((missing: string[]) => {
      this.modelStatus = missing.length === 0 ? 'All native models loaded' : `Model setup needed: ${missing.join(', ')}`;
      this.status = this.modelStatus;
    }).catch((e: Error) => { this.modelStatus = `Native model setup failed: ${e.message}`; this.status = this.modelStatus; });
  }

  private answer(query: string): string {
    const hits: CropDoc[] = retrieve(query, 3);
    if (hits.length === 0) {
      return 'I can currently answer questions about the 17 supported classes for banana, cassava, maize, rice and tomato. Mention the crop or describe the leaf symptoms.\n\nA halin yanzu zan iya amsa tambayoyi kan rukunan ganyen ayaba, rogo, masara, shinkafa da tumatir guda 17. Ka faɗi amfanin gonar ko alamomin ganyen.';
    }
    const context = hits.map((d: CropDoc) => `${d.title_en} / ${d.title_ha}\n${d.text_en}\n${d.text_ha}`).join('\n\n');
    const safeFallback = fallback(hits);
    try {
      const generated = HIE_NATIVE.generate('You are HIE, a cautious agricultural assistant. Answer in clear Hausa and English when useful. Use only the retrieved crop knowledge. Never prescribe chemicals, medicines, doses or unsafe treatments. If uncertain, say so.', `Question: ${query}\n\nRetrieved crop knowledge:\n${context}`);
      const lower = generated.toLowerCase();
      const unsafe = ['amoxicillin','antibiotic','paraquat','glyphosate','dichlorvos','chlorpyrifos','kerosene','diesel','petrol','bleach'].some((term: string) => lower.includes(term)) || /\d+(?:[.,]\d+)?\s*(mg|ml|g|kg|litre|liter|ppm|%|tbsp|tsp)\b/i.test(generated);
      if (generated.length >= 40 && !unsafe) return generated + '\n\nScreening aid only — confirm with an agricultural extension officer before treatment.';
    } catch (_) {}
    return safeFallback + '\n\nScreening aid only — confirm with an agricultural extension officer before treatment.\nWannan taimakon tantancewa ne kawai — ka tabbatar da jami’in noma kafin yin magani.';
  }

  private sendQuestion(): void {
    const q: string = this.question.trim();
    if (q.length === 0) return;
    const userMessage: ChatMessage = { id: this.nextId++, fromUser: true, text: q };
    const reply: ChatMessage = { id: this.nextId++, fromUser: false, text: this.answer(q) };
    this.messages = [...this.messages, userMessage, reply];
    this.question = '';
    this.status = 'Answered from bilingual offline crop knowledge';
  }

  private async checkPhoto(): Promise<void> {
    if (this.busy) return; this.busy = true; this.status = 'Choose a clear leaf photo…';
    try { const result = await chooseAndClassifyLeaf(); const pct = Math.round(result.score * 100);
      if (result.score < 0.5) this.messages = [...this.messages, { id: this.nextId++, fromUser: false, text: 'I am not confident about this photo. Please retake it in good light with one leaf filling the frame.' }];
      else { const q = result.label.replace(/__/g, ' '); const hits = retrieve(q, 1); const detail = hits.length ? fallback(hits) : q; this.messages = [...this.messages, { id: this.nextId++, fromUser: false, text: `Possible finding: ${q} (${pct}% model score).\n\n${detail}\n\nScreening aid only — confirm with an agricultural extension officer.` }]; }
      this.status = 'Photo classification complete';
    } catch (e) { this.status = `Photo check unavailable: ${String(e)}`; } finally { this.busy = false; }
  }
  private async recordQuestion(): Promise<void> {
    if (this.busy) return; this.busy = true; this.status = 'Listening… speak clearly in Hausa or English.';
    try { const pcm = await recordForAsr(20); const text = HIE_NATIVE.transcribe(pcm); if (text.trim().length > 0) { this.question = text; this.status = 'Speech transcribed. Review and send your question.'; } else this.status = 'No speech detected. Try again.'; }
    catch (e) { this.status = `Speech recognition unavailable: ${String(e)}`; } finally { this.busy = false; }
  }
  private async speakLast(): Promise<void> {
    const last = this.messages.length > 0 ? this.messages[this.messages.length - 1] : null; if (last === null || last.fromUser) return;
    try { const pcm = HIE_NATIVE.synthesize(last.text, this.selectedVoice); await playPcm16(pcm, HIE_NATIVE.sampleRate()); this.status = `Played Hausa speaker ${this.selectedVoice}.`; } catch (e) { this.status = `Hausa TTS unavailable: ${String(e)}`; }
  }
  build() {
    Column() {
      Row() {
        Text('HIE').fontSize(24).fontWeight(FontWeight.Bold).fontColor('#F2F2F2');
        Column() {
          Text('Crop assistant').fontSize(16).fontWeight(FontWeight.Medium).fontColor('#F2F2F2');
          Text('Hausa · English').fontSize(12).fontColor('#B5B5B5');
        }.alignItems(HorizontalAlign.Start).margin({ left: 12 });
        Blank();
        Text('17 CLASSES').fontSize(10).fontColor('#B5B5B5').backgroundColor('#333333').padding({ left: 10, right: 10, top: 7, bottom: 7 }).borderRadius(12);
      }
      .width('100%').padding(16).backgroundColor('#1F1F1F');

      Scroll() {
        Column({ space: 12 }) {
          ForEach(this.messages, (msg: ChatMessage) => {
            Row() {
              if (!msg.fromUser) {
                Text(msg.text).fontSize(14).fontColor('#ECECEC').lineHeight(21).padding(14)
                  .backgroundColor('#292929').borderRadius(14).width('92%');
              } else {
                Blank();
                Text(msg.text).fontSize(14).fontColor('#161616').lineHeight(21).padding(14)
                  .backgroundColor('#D7E8C4').borderRadius(14).width('88%');
              }
            }.width('100%');
          }, (msg: ChatMessage) => msg.id.toString());
        }.width('100%').padding({ left: 14, right: 14, top: 16, bottom: 16 });
      }.layoutWeight(1).width('100%');

      Column({ space: 8 }) {
        Text(this.status).fontSize(11).fontColor('#A9A9A9').width('100%');
        Text(this.modelStatus).fontSize(10).fontColor('#888888').width('100%');
        Row({ space: 8 }) {
          TextInput({ placeholder: 'Ask about crop symptoms…', text: this.question })
            .layoutWeight(1).fontColor('#F2F2F2').placeholderColor('#9B9B9B')
            .backgroundColor('#292929').borderRadius(18)
            .onChange((value: string) => { this.question = value; });
          Button('↑').width(52).height(48).fontSize(20).fontColor('#161616')
            .backgroundColor('#D7E8C4').onClick(() => this.sendQuestion());
        }.width('100%');
        Row({ space: 10 }) {
          Button(this.busy ? 'Working…' : 'Mic').layoutWeight(1).fontSize(12).fontColor('#EAEAEA')
            .backgroundColor('#333333').onClick(() => { this.recordQuestion(); });
          Button(this.busy ? 'Checking…' : 'Photo check').layoutWeight(1).fontSize(12).fontColor('#EAEAEA')
            .backgroundColor('#333333').onClick(() => { this.checkPhoto(); });
          Button(this.readAloud ? 'Read aloud: on' : 'Read aloud: off').layoutWeight(1).fontSize(12)
            .fontColor('#EAEAEA').backgroundColor('#333333')
            .onClick(() => { this.readAloud = !this.readAloud; if (this.readAloud) this.speakLast(); else this.status = 'Read aloud disabled'; });
        }.width('100%');
        Row({ space: 8 }) {
          Text('Hausa voice').fontSize(12).fontColor('#B5B5B5');
          ForEach([2, 15, 18], (voice: number, index: number) => {
            Button(`Voice ${index + 1}`).fontSize(11).fontColor(this.selectedVoice === voice ? '#161616' : '#DADADA')
              .backgroundColor(this.selectedVoice === voice ? '#D7E8C4' : '#333333')
              .onClick(() => { this.selectedVoice = voice; this.status = `Selected Hausa speaker ${voice}; saved for this session.`; });
          }, (voice: number) => voice.toString());
        }.width('100%');
      }.padding(14).backgroundColor('#1F1F1F').width('100%');
    }
    .width('100%').height('100%').backgroundColor('#161616');
  }
}
