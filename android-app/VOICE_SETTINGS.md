# HIE voice settings

The Android app exposes three curated Hausa TTS speaker IDs supplied for the
VelkroLM Hausa TTS model:

| HIE option | Model speaker ID |
|---|---:|
| Hausa Voice 1 | 2 |
| Hausa Voice 2 | 15 |
| Hausa Voice 3 | 18 |

The selection is stored in Android app-private preferences under
`hie_voice_settings/hausa_speaker_id`. Voice 1 (speaker 2) is the default for
existing installs and first launch.

Open the navigation drawer and choose **Hausa voice** to select a voice.
**Save & preview** stores the selection and synthesizes a short Hausa sample.
The selected ID is passed directly to `hie_tts_synth`; no model retraining or
speaker remapping is performed.

The app still requires the existing Hausa TTS model files under its model
directory. This change does not add or redistribute model weights.

## Validation note

The source-level integration was checked for all three IDs, persistence,
preview wiring, and native speaker argument selection. An Android Gradle build
and on-device audio listening test must still be run in an Android build
environment. The English Android TTS route is not included in this patch;
this patch specifically exposes the three Hausa voices without changing the
existing speech pipeline.
