# DocuForge: AI Documentary Pipeline
 
Turns a topic and trusted sources into a narrated documentary package on Kaggle, ready to finish in Adobe Premiere Pro 2024.
 
> **Status: work in progress.** The pipeline is designed but not yet built or tested. Everything below describes the planned behavior.
 
## Planned features
 
- Source-based research, with fact and script approval before generation
- Narration with automatic speech quality checks
- 2-3 video candidates per shot; the best goes on the timeline, the rest are kept
- More shots automatically for longer narration
- Maps, charts, titles and "AI reconstruction" labels drawn as graphics
- Resume after interruption, memory management and fallbacks
- Export to FCP 7 XML and SRT, packaged as RAR or ZIP
 
## Workflow
 
```mermaid
flowchart LR
  A[Research] --> B[Script] --> C[Narration] --> D[Shot plan]
  D --> E[Keyframes] --> F[Video] --> G[Graphics and sound]
  G --> H[Timeline] --> I[Package]
```
 
## Target environment
 
- Kaggle notebook with 2 x NVIDIA T4
- About 30 GPU hours per week and 20 GB of saved output
- Adobe Premiere Pro 2024 on your own computer
 
## Candidate models
 
These still need testing on T4. Check each license before use.
 
| Task | Candidate |
|---|---|
| Script | 7-9B instruct LLM, 4-bit |
| Images | FLUX.2 klein 4B |
| Video | HunyuanVideo 1.5 (fallback: Wan 2.2 TI2V-5B) |
| Narration | Kokoro (English), Chatterbox Multilingual (Hindi) |
| Speech check | faster-whisper |
| Upscaling | Real-ESRGAN |
 
HunyuanVideo's license excludes the EU, UK and South Korea. Urdu narration is not yet verified.
 
## Planned usage
 
```bash
python run.py dry-run    # test the flow with stub models
python run.py run        # start a new project
python run.py resume     # continue after a stop or approval
python run.py export     # rebuild the timeline and package
```
 
Set the topic, language, sources and remaining GPU hours in `config.yaml`.
 
## Importing into Premiere Pro
 
1. Extract the whole archive.
2. Run `premiere/fix_paths.py`, or relink the media in Premiere.
3. Import `premiere/timeline.xml`.
4. Import `premiere/subtitles.srt` and add it to the timeline.
5. Save the project as `.prproj`.
 
## Roadmap
 
- [ ] Resume and error handling
- [ ] CPU dry run
- [ ] Premiere import test
- [ ] T4 resource calibration
- [ ] Narration and quality checks
- [ ] Visual consistency test
- [ ] One complete chapter
- [ ] Full documentary
- [ ] Two-GPU processing
 
## Responsible use
 
- Every factual claim needs a source.
- Never present AI-generated scenes as real footage.
- Use only media you have rights to, and clone a voice only with permission.
 
## License
 
Not yet chosen.
 
