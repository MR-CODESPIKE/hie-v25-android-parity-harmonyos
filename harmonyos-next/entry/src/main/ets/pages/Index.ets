import { retrieve, CropDoc } from '../services/CropKnowledge';
import { HIE_NATIVE } from '../services/NativeHie';
import { chooseAndClassifyLeaf, takeAndClassifyLeaf } from '../services/PhotoClassifier';
import { recordWhile, playPcm16, stopPlayback } from '../services/AudioIO';
import { installModels } from '../services/ModelFiles';
import { abilityAccessCtrl, common } from '@kit.AbilityKit';
import { preferences } from '@kit.ArkData';

interface ChatMessage { id: number; fromUser: boolean; text: string; hausa: boolean }

@Entry
@Component
struct Index {
  @State private question: string = '';
  @State private messages: ChatMessage[] = [];
  @State private hausa: boolean = true;
  @State private voice: number = 2;
  @State private status: string = '';
  @State private busy: boolean = false;
  @State private recording: boolean = false;
  @State private big: boolean = false;
  private turn: number = 0;
  private nextId: number = 1;
  private transcribing: boolean = false;
  private session: number = 0;

  private tr(ha: string, en: string): string { return this.hausa ? ha : en; }
  private context(): common.UIAbilityContext { return getContext(this) as common.UIAbilityContext; }
  private store(): preferences.Preferences { return preferences.getPreferencesSync(this.context(), { name: 'hie' }); }
  private save(key: string, value: preferences.ValueType): void { const p = this.store(); p.putSync(key, value); p.flush(); }

  aboutToAppear(): void {
    this.hausa = this.store().getSync('hausa', true) as boolean;
    this.voice = this.store().getSync('voice', 2) as number;
    this.big = this.store().getSync('big', false) as boolean;
    this.messages = JSON.parse(this.store().getSync('chat', '[]') as string) as ChatMessage[];
    this.nextId = this.messages.reduce((n: number, m: ChatMessage) => Math.max(n, m.id + 1), 1);
    this.loadModels();
  }

  private async loadModels(): Promise<void> {
    this.status = this.tr('Ana shirya samfura…', 'Preparing the models…');
    try {
      const missing: string[] = await HIE_NATIVE.openModels(await installModels(this.context()));
      this.status = missing.join(', ');
    } catch (e) { this.status = `Model setup failed: ${JSON.stringify(e)}`; }
  }

  private add(fromUser: boolean, text: string): void {
    this.messages = [...this.messages, { id: this.nextId++, fromUser: fromUser, text: text, hausa: this.hausa }];
    this.save('chat', JSON.stringify(this.messages.slice(-50)));
  }

  private safe(text: string): boolean {
    const t = text.toLowerCase();
    const banned = ['amoxicillin', 'antibiotic', 'paraquat', 'glyphosate', 'dichlorvos', 'chlorpyrifos', 'kerosene', 'diesel', 'petrol', 'bleach'];
    const parts = t.split(/[.!?\n]+/).map((x: string) => x.trim()).filter((x: string) => x.length > 8);
    const repeats = parts.some((x: string) => parts.filter((y: string) => y === x).length >= 3);
    return t.length >= 40 && !repeats && !banned.some((w: string) => t.includes(w)) && !/\d+([.,]\d+)?\s*(mg|ml|g|kg|litres?|liters?|l|ppm|%|tbsp|tsp)\b/.test(t);
  }

  private checked(d: CropDoc): string {
    return this.tr(`${d.title_ha}\n\n${d.text_ha}\n\nKa tuntuɓi jami'in noma kafin yin magani.`,
      `${d.title_en}\n\n${d.text_en}\n\nConfirm with an extension officer before treatment.`);
  }

  private async send(): Promise<void> {
    const q = this.question.trim();
    if (q.length === 0 || this.busy) return;
    const past = this.messages.slice(-4);
    this.add(true, q);
    this.question = '';
    let hits: CropDoc[] = retrieve(q, 2);
    for (let i = past.length - 1; i >= 0 && hits.length === 0; i--) hits = retrieve(past[i].text.slice(0, 120), 2);
    if (hits.length === 0) {
      this.add(false, this.tr('Sannu! Ka faɗa mini amfanin gona (ayaba, rogo, masara, shinkafa ko tumatir) da alamomin da ka gani.',
        'Hello! Tell me the crop (banana, cassava, maize, rice or tomato) and what you see.'));
      return;
    }
    let reply = this.checked(hits[0]);
    const mine = this.turn;
    this.busy = true;
    this.status = this.tr('Ina tunani…', 'Thinking…');
    if (HIE_NATIVE.hasLlm()) {
      try {
        const history = past.map((m: ChatMessage) => (m.fromUser ? 'Farmer: ' : 'HIE: ') + m.text.slice(0, 200)).join('\n');
        const knowledge = hits.map((d: CropDoc) => `${d.title_en}\n${d.text_en}\n${d.text_ha}`).join('\n\n');
        const text = await HIE_NATIVE.generateAsync('You are HIE, a careful farm assistant. Use only the retrieved knowledge. No chemicals, medicines or doses.',
          `${history}\nFarmer: ${q}\nReply only in ${this.tr('Hausa', 'English')}.\n\nRetrieved knowledge:\n${knowledge}`);
        if (this.safe(text)) reply = text + this.tr("\n\nKa tuntuɓi jami'in noma kafin yin magani.", '\n\nConfirm with an extension officer before treatment.');
      } catch (_) {}
    }
    if (mine === this.turn) this.add(false, reply);
    this.busy = false;
    this.status = '';
  }

  private async checkPhoto(fromCamera: boolean): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    try {
      const result = fromCamera ? await takeAndClassifyLeaf(this.context()) : await chooseAndClassifyLeaf();
      const hits = retrieve(result.label.replace(/__/g, ' ').replace(/_/g, ' '), 3);
      const found = hits.find((d: CropDoc) => d.label === result.label);
      this.add(false, result.score >= 0.5 && found !== undefined ? this.checked(found) :
        this.tr('Ban tabbata ba. Ka sake ɗaukar hoton ganye guda a cikin haske.', 'I am not sure. Retake one leaf in good light.'));
    } catch (e) { this.status = `${JSON.stringify(e)}`; }
    this.busy = false;
  }

  private async show(pcm: Int16Array, typed: string, session: number): Promise<void> {
    this.transcribing = true;
    try {
      const said = await HIE_NATIVE.transcribeAsync(pcm);
      if (session === this.session) this.question = `${typed} ${said}`.trim();
    } catch (e) { this.status = `${JSON.stringify(e)}`; }
    this.transcribing = false;
  }

  private async listen(): Promise<void> {
    if (this.recording || this.busy) return;
    this.recording = true;
    const session = ++this.session;
    const typed = this.question.trim();
    try {
      const grant = await abilityAccessCtrl.createAtManager().requestPermissionsFromUser(this.context(), ['ohos.permission.MICROPHONE']);
      if (grant.authResults[0] === 0 && this.recording) {
        const pcm = await recordWhile(() => this.recording, (part: Int16Array) => { if (!this.transcribing) this.show(part, typed, session); });
        if (pcm.length > 8000) await this.show(pcm, typed, session);
      }
    } catch (e) { this.status = `${JSON.stringify(e)}`; }
    this.recording = false;
  }

  private async speak(text: string): Promise<void> {
    try { await playPcm16(HIE_NATIVE.synthesize(text.slice(0, 300), this.voice), HIE_NATIVE.sampleRate()); }
    catch (e) { this.status = `${JSON.stringify(e)}`; }
  }

  build() {
    Column({ space: 8 }) {
      Row({ space: 8 }) {
        Text('HIE').fontSize(22).fontColor('#F2F2F2').layoutWeight(1);
        Button(this.hausa ? 'English' : 'Hausa').fontSize(12).backgroundColor('#333333')
          .onClick(() => { this.hausa = !this.hausa; this.save('hausa', this.hausa); });
        if (this.hausa) {
          Button(`Murya ${[2, 15, 18].indexOf(this.voice) + 1}`).fontSize(12).backgroundColor('#333333')
            .onClick(() => { this.voice = this.voice === 2 ? 15 : (this.voice === 15 ? 18 : 2); this.save('voice', this.voice); });
        }
        Button(this.big ? 'A-' : 'A+').backgroundColor('#333333').onClick(() => { this.big = !this.big; this.save('big', this.big); });
        Button('■').backgroundColor('#333333').onClick(() => { this.turn++; stopPlayback(); this.status = ''; });
        Button('✎').backgroundColor('#333333').onClick(() => { if (!this.busy) { this.messages = []; this.save('chat', '[]'); } });
      }.width('100%');
      Scroll() {
        Column({ space: 10 }) {
          if (this.messages.length === 0) {
            ForEach(this.hausa ? ['Ganyen masara na da tsutsa', 'Ganyen tumatir na murɗewa', 'Cutar rogo'] :
              ['Worms on my maize leaves', 'My tomato leaves are curling', 'Cassava disease'], (q: string) => {
              Button(q).backgroundColor('#292929').fontSize(this.big ? 20 : 15)
                .onClick(() => { this.question = q; this.send(); });
            }, (q: string) => q);
          }
          ForEach(this.messages, (m: ChatMessage) => {
            Column() {
              Text(m.text).fontSize(this.big ? 20 : 15).fontColor('#ECECEC').padding(12).borderRadius(14)
                .backgroundColor(m.fromUser ? '#3A4A2E' : '#292929');
              if (!m.fromUser && m.hausa && this.hausa) {
                Text('🔊').fontSize(20).padding(8).onClick(() => { this.speak(m.text); });
              }
            }.width('100%').alignItems(m.fromUser ? HorizontalAlign.End : HorizontalAlign.Start);
          }, (m: ChatMessage) => `${m.id}-${this.big}-${this.hausa}`);
        }.width('100%');
      }.layoutWeight(1);
      Text(this.status).fontSize(11).fontColor('#A9A9A9').width('100%');
      Row({ space: 6 }) {
        Button('+').backgroundColor('#333333').onClick(() => { this.checkPhoto(false); });
        Button('📷').backgroundColor('#333333').onClick(() => { this.checkPhoto(true); });
        TextInput({ placeholder: this.tr('Rubuta tambayarka', 'Type your question'), text: this.question })
          .layoutWeight(1).fontColor('#F2F2F2').backgroundColor('#292929')
          .onChange((v: string) => { this.question = v; });
        if (this.hausa) {
          Button(this.recording ? '●' : '🎤').backgroundColor('#333333')
            .onTouch((e: TouchEvent) => {
              if (e.type === TouchType.Down) this.listen();
              else if (e.type === TouchType.Up || e.type === TouchType.Cancel) this.recording = false;
            });
        }
        Button('↑').backgroundColor('#4C6B35').onClick(() => { this.send(); });
      }.width('100%');
    }.padding(12).width('100%').height('100%').backgroundColor('#161616');
  }
}
