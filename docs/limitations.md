# Limitations and release review

**Current face-detection coverage is insufficient for reliable unattended anonymisation.** On fresh Galaxy S24 footage, YuNet left 20 of 36 labeled face instances completely unmasked, and SCRFD-500MF left 21. These counts apply to that sample. [Final report](final_report.md#measured-results)

Face masking reduces visual identifiability. A missed face is a privacy failure, even when it appears for one frame. Recall and coverage on a held-out sample measure risk on that sample. Retained audio, clothing, tattoos, surroundings and metadata can still identify people.

| Failure mode | Mitigation to test | Remaining risk |
| --- | --- | --- |
| Small or distant faces | Test higher inference resolution or overlapping tiles, measure by face size and inspect full-resolution output. | Faces can fall below the detector's useful pixel range or lose detail in decoding. |
| Profile, truncation, low light and occlusion | Tune for recall on representative clips, retain short padded tracks and evaluate a stronger second detector if warranted. | First appearance, long occlusions and unusual views can still expose a face. |
| Movement, camera pans and crossings | Search every frame. Gate motion predictions and retain padded fresh detections when associations are uncertain. | Forecasts can drift and smoothing can lag. |
| Shot changes and flicker | Reset tracks at cuts or timing discontinuities. Check the first frame after each cut and measure consecutive under-coverage per track. | Dissolves and rapid exposure changes are hard to classify. |
| Weak blur or pixelation | Inspect face-size-dependent mask strength and edge coverage at full resolution. Use solid coverage when the release requires stronger obscuration and the mode is available. | Partial masking and small block sizes can preserve recognizable detail. |
| Audio, timing and video quality | Inspect selected streams with FFprobe, review start/end sync and timing, and compare quality outside masks. Offer explicit audio removal. | Re-encoding is lossy and retaining audio preserves voices. |
| Decode, inference or write failure | Halt publication and check cleanup on simulated failure. | OS interruption may leave a staged file requiring local cleanup. |
| Local data retention | Keep real clips, annotations, logs containing frame-level data and staged files outside synced paths and Git. Keep output local until review. | Local storage, backups and unauthorized users with device access still matter. |

Before distributing sensitive footage, review the exported video in full, using frame-by-frame inspection around reveals, entrances, difficult conditions and cuts. Check that the file contains only the approved streams and review retained audio for sensitive content. Correct or reject exports with known exposure. If the consequence of a miss is high and coverage cannot be verified, keep the clip private.
