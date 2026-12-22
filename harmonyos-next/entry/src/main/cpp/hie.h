/* hie: on-device models for Hausa speech and crop disease (C interface).
 * Calls on one handle must not overlap. Functions returning -1 or NULL failed:
 * read hie_last_error() on the same thread. */
#ifndef HIE_H
#define HIE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

const char* hie_last_error(void);
const char* hie_version(void);

/* crop disease classifier (crop.hie from tools/convert.py) */
typedef struct Crop hie_crop;
hie_crop* hie_crop_open(const char* path, int threads);
void hie_crop_close(hie_crop*);
int hie_crop_class_count(const hie_crop*);
const char* hie_crop_label(const hie_crop*, int index);
/* rgb: width*height*3 bytes. Fills `out` with one probability per class, returns the class count. */
int hie_crop_classify(const hie_crop*, const uint8_t* rgb, int width, int height, float* out, int out_len);

/* speech recognition (asr.hpk from `pack asr`, asr_vocab.txt) */
typedef struct Asr hie_asr;
hie_asr* hie_asr_open(const char* model_hpk, const char* vocab_txt, int threads);
void hie_asr_close(hie_asr*);
/* 16 kHz mono samples -> UTF-8 text; returns its length in bytes */
int hie_asr_transcribe(const hie_asr*, const int16_t* pcm, int samples, char* out, int cap);
int hie_asr_transcribe_f32(const hie_asr*, const float* pcm, int samples, char* out, int cap);

/* speech synthesis (folder with the .hpk files and tts.cfg) */
typedef struct Speech hie_tts;
hie_tts* hie_tts_open(const char* dir, int threads);
void hie_tts_close(hie_tts*);
/* speaker < 0: default voice; steps <= 0: 4; speed <= 0: 1.0. Returns samples (mono). */
int hie_tts_synth(hie_tts*, const char* utf8_text, int speaker, int steps, float speed, int seed);
const int16_t* hie_tts_audio(const hie_tts*); /* valid until the next synth or close */
int hie_tts_sample_rate(void);                /* 22050 */

/* text model (llm.hpk from `pack llm`, llm_tok.txt). Blocks until the reply is complete. */
typedef struct Llm hie_llm;
hie_llm* hie_llm_open(const char* model_hpk, const char* tokenizer_txt, int threads);
void hie_llm_close(hie_llm*);
/* system may be NULL; returns the reply length in bytes, or -1 */
int hie_llm_generate(const hie_llm*, const char* system, const char* user, int max_new, char* out, int cap);

#ifdef __cplusplus
}
#endif
#endif
