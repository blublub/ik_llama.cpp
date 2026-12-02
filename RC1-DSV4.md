# RC1 (DeepSeek V4/V4.1): Änderungen, Messwerte, offene Punkte

Branch `rc1-dsv4`, Stand 02.12.2026. Upstream-Basis ist `18a84aae0` (ikawrakow/ik_llama.cpp).

## Commits (neueste zuletzt)

| Commit | Inhalt | Dateien |
|---|---|---|
| Merges | #3055 (V4.1-Loader), #3070 (DFlash K/V in Blöcken) | |
| `08dbc59e0` | Produktionsstand: MoE-Cache-Overlap (Neuaufbau von #3060, standardmäßig an, `LLAMA_MOE_OVERLAP=0` schaltet ab) + optionale 1-GB-Hugepages für gepinnten Host-Speicher (`GGML_CUDA_HOST_MALLOC_HUGETLB=1`, ungenutzt) | ggml-backend.cpp, ggml-cuda.cu, llama-build-context.*, llama-moe-cache.* |
| `3d873ff57` | **Router-Fusion** + **HC-Fusion** (CUDA) | topk-moe.cu/.cuh, norm.cu/.cuh, ggml-cuda.cu, graphs/build_deepseek4.cpp |
| `ec8b2c1f9` | **per-step-Checkpoint bis 32 Zeilen** (Nachlauf-Fix) | llama-dsv4.cpp/.h |
| `522d49285` | Router: Normierung wie `k_sum_rows_div` (kein 0/0 mehr) + Prüfmodus `GGML_CUDA_SQRTSP_CHECK` | topk-moe.cu/.cuh, ggml-cuda.cu |

## 1. Router-Fusion (sqrt-softplus) — `ggml/src/ggml-cuda/topk-moe.cu`
- **Kernel:** `topk_moe_sqrtsp_cuda` mit einem Warp pro Token. Er rechnet:
  - `p = sqrt(softplus(logit))`
  - `sel = p + bias` (nur für die Auswahl)
  - Top-k über `sel`
  - Gewichte `p[ids]`, normiert wie in `k_sum_rows_div_f32` (Butterfly-Warp-Summe, Multiplikation mit dem Kehrwert, `sum > 0 ? 1/sum : 0`)
- **Dispatcher** (`ggml-cuda.cu`, Fall `GGML_UNARY_OP_SQRT_SOFTPLUS`):
  - Muster `UNARY → RESHAPE → ADD(bias) → ARGSORT → VIEW → GET_ROWS → RESHAPE → SUM_ROWS → DIV`, alle Quellen werden geprüft (`ggml_cuda_can_fuse_topk_moe_sqrtsp`).
  - Unterstützt 64/128/256/384/512 Experten, k ≤ 32.
- **Hintergrund:** Die vorhandene topk-moe-Fusion greift nur ab `SOFT_MAX`. DeepSeek V4 nutzt sqrt-softplus. Bisher liefen 6–7 Einzelkernel, darunter Argsort in 1 Block mit 11 µs pro Layer.
- **Schalter:**
  - `GGML_CUDA_NO_SQRTSP_TOPK=1`: Fusion aus.
  - `GGML_CUDA_SQRTSP_CHECK=1`: Prüfmodus, rechnet beide Pfade und vergleicht. Nur mit `GGML_CUDA_DISABLE_GRAPHS=1` verwenden.
- **Ergebnis (V4.1):**
  - Router 2,1 µs statt ~15 µs pro Layer, GPU −0,53 ms/Token, Ausgabe +1,2–1,7 %.
  - KLD gegen den unfusionierten Pfad (V4.1, 2×32k Token): 0,0028, gleicher Top-1 99,0 %, PPL-Verhältnis 1,0002 ± 0,0005. Bei ub 32: KLD 0,0008, Top-1 99,5 %.
  - Laut Prüfmodus sind IDs und Gewichte bitgleich, außer bei **exakten Gleichständen** im Auswahlwert. Das sind 1–4 von ~43.000 Wahlen pro Layer-Aufruf bei 7k Token, beim Decode keine. Dort entscheidet der Argsort nach seinem Sortiernetz, die Fusion nach der niedrigsten Expertennummer. Beides ist gültig. Weil MoE solche Kipp-Entscheidungen verstärkt, liegt die KLD nicht bei 0.

## 2. HC-Fusion: RMSNorm ohne Gewicht + kleine GEMM — `ggml/src/ggml-cuda/norm.cu`
- **Graph:** `build_hc_pre()` (V4/V4.1) rechnet `rms_norm(flat[n_embd*hc])` → `mul_mat(hc_fn [20480×24])` → `hc_pre`.
  - Die Norm hat kein Gewicht, also gilt `W·(x/r) = (W·x)/r`.
  - Hinweis im Graph: `normed->op_params[1] = 1` (`graphs/build_deepseek4.cpp`). Er besagt, dass nur der folgende `mul_mat` die Norm liest.
- **Kernel:**
  - `k_rms_norm_mul_mat_partial`: Split-K, Blöcke à 128 Elemente, alle Zeilen plus Quadratsumme.
  - `k_rms_norm_mul_mat_final`: Reduktion in fester Reihenfolge (deterministisch), dann Skalierung.
  - Greift für ≤ 32 Token (Decode und Verify-Batches), Gewichte in F32/F16/BF16.
- **Schalter:** `GGML_CUDA_NO_RMS_MM=1`.
- **Ergebnis:**
  - HC-Kosten 1,25 → 0,56 ms/Token, Ausgabe zusätzlich +2,9 % (A/B 39,5/39,6 → 40,7/40,7 t/s).
  - KLD bei ub 32: 0,0027, Top-1 99,3 %, PPL 0,9985 ± 0,0010.
  - Mit Router und HC zusammen (ub 32): KLD 0,0027, Top-1 99,2 %, PPL 0,9984 ± 0,0009, **kein NaN**. Das NaN trat in einer früheren Router-Version auf, die `p/sum` ohne `sum>0`-Absicherung rechnete. Es ist behoben.

## 3. per-step-Checkpoint bis 32 Zeilen — `src/llama-dsv4.cpp/.h`
- **Problem:** `DSV4_PER_STEP_MAX_STATE_ROWS = 8`. Mit `--spec-type suffix:n_max=31` (32 Verify-Zeilen) fiel der automatische Modus auf **gpu-fallback** zurück. Bei jeder Teil-Ablehnung wurde dann der Basiszustand wiederhergestellt und das **angenommene Präfix neu decodiert** (`common_speculative_checkpoint_restore`).
- **Kosten des Replays:**
  - 27 ms bei 0 angenommenen Token, bis 134 ms bei 21–31 angenommenen Token.
  - Betroffen sind 35 % der Draft-Runden, insgesamt ~5,5 % der Decode-Zeit.
- **Änderung:**
  - Grenze 8 → 32.
  - `dsv4_per_step_capture_group`: Wenn die Quellzeilen 0..n-1 zusammenhängen, genügt **eine** asynchrone Kopie pro Zustandstensor statt einer pro Zeile und Tensor. Sonst läuft der alte Weg.
  - Puffer: 0,04 MiB Basis + 0,62 MiB Delta.
- **Ergebnis** (V4.1, spec-mix: 3 Durchgänge × 6 Aufgaben, verschiedene Fragen pro Durchgang, Fusionen aus):

  | Modus | gesamt t/s | Überarbeiten | Struktur | Chat | Draft-Annahme |
  |---|---|---|---|---|---|
  | gpu-fallback | 51,6 / 51,6 | 68,2 | 45,3 | 36,7 | 70 % |
  | per-step | 55,3 / 55,5 | 76,1 | 51,7 | 37,1 | 70 % |

  Das sind **+7,4 %**.
- **Testsuite 2** (lange Dokumente, 92k Token Prompt gesamt): 41,4 → 42,2 t/s (+1,9 %). Beim Extrahieren sinkt die Draft-Annahme aber von 54 % auf 46 %. **Offen:** Ist das harmlos (andere Textverläufe) oder ein Zustandsproblem über Kompressorgrenzen? Der Antwortvergleich ohne Spekulation, gpu-fallback und per-step läuft.

## Gemessene Grundlage
- **Hardware:** TR PRO 7965WX (4 CCDs), 512 GB DDR5, 1× RTX 6000D (sm_120, 156 SMs, 84 GB).
- **Modell:** DeepSeek-V4.1-Flash UD-IQ3_S, hybrid: Experten-Cache 27–28 GB auf der GPU, `--moe-cache-cpu-share 0.9`, `-ot exps=CPU`, `-b/-ub 8192`, KV q8_0, Kontext 512k.

GPU-Profil nach RC1 (Decode, ms/Token):

| Bereich | ms/Token |
|---|---|
| mmvq | 10,4 |
| Flash-Attention | 2,02 |
| FA-stream-k-Fixup | 0,37 |
| fused_rms_norm | 0,51 |
| HC Phase 1 + 2 | 0,56 |
| cuBLAS-f32-GEMV (Router-Logits) | 0,39 |
| quantize_q8_1 | 0,30 |
| hc_pre | 0,22 |
| **gesamt** | **16,08** (vorher 17,26) |

## Offene Ideen (bitte gern kritisch prüfen)
1. **HC:**
   - Phase 1 erreicht erst ~430 GB/s. Abhilfe: float4-Loads, mehr Blöcke bzw. 2D-Aufteilung.
   - Phase 1+2 in einem Kernel („letzter Block reduziert“).
   - `hc_pre` (Sigmoid/Sinkhorn, 1 Block, 2,5 µs) in die Reduktion ziehen. Ziel 0,78 → ~0,25 ms.
2. **Flash-Attention Decode (D=512, MQA mit 64 Q-Heads auf 1 KV-Head):**
   - Heute 47 µs + 8,6 µs Fixup pro Layer bei kurzem Kontext. Das ist latenz- bzw. belegungsgebunden: ncols2=16 (K/V 4× geladen), 2 Warps pro Block, 128 Blöcke.
   - Idee: eigener Decode-Pfad mit allen 64 Heads pro Kachel, mehr Warps, Split-KV ohne stream-k. Ziel ~1,5 ms/Token.
   - Vorher bei langem Kontext profilieren (KV-Dequantisierung q8_0→f16, Indexer).
3. Router-Logits als f32-GEMV (7,8 MB/Layer): BF16 würde die Bandbreite halbieren. Wegen der Routing-Empfindlichkeit nur mit KLD-Test.
4. per-step: Die gesunkene Draft-Annahme bei langen Dokumenten klären (siehe oben).
