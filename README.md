# Are LLM Judges Biased?
### An audit of LLM-as-a-judge labels on student essays, with human-feedback alignment

DATA 512: Human-Centered Data Science, final project. Doyoung Jung, December 2026.

## Abstract
For traditional machine learning systems, evaluating model performance is relatively straightforward. For agent systems, large language models (LLMs) are increasingly used as *judges*: automated reviewers that score or classify a piece of input based on preset guidelines. From a human-centered perspective, if a judge is biased in any way or produces inconsistent verdicts towards a specific demographic, it could penalize end-users in unexpected ways.

I tested this with 247 student essays from the WI+LOCNESS corpus (50 by native speakers, 197 by learners at CEFR levels A1–B2). Every essay was scored by the same hostility prompt run on 13 judge configurations: the default Databricks judge model, five model families (Claude, GPT, Gemini, GLM, Kimi) and eight GPT versions. I found **no detectable difference between native and non-native writers** (8.0% vs 6.1% rejected, p = 0.87; no model showed a significant gap). I did find **large, significant differences between judge models** where rejection rates ranged from 0.8% to 6.9%. The "strict" judges appeared to read the prompt literally, flagging violence that is *depicted* in fiction or analysis rather than hostile *tone*. Aligning three judges to my written labeling standard with MemAlign (42 labeled training essays) raised held-out accuracy to 94.4% for all three and increased unanimous agreement from 14 to 16 of 18 test essays, although the test set is small. The main takeaway from the project is that *which model you pick* matters far more than *who wrote the text*, and ambiguous judge instructions are themselves a fairness risk.

## Results
* **No writer bias detected.** Native and non-native essays were rejected at similar rates by every judge, with the limitation that this sample would only be able to detect large gaps.
* **The judge model matters.** Swapping the model changed rejection rates up to ~9× on the same essays. GPT-6-sol and GPT-5.6-sol were significantly "stricter" than the other models; GPT-5.4 and earlier behaved like Claude, Gemini, GLM and Kimi. We didn't see significant differences between closed vs open-weight models, or western vs eastern developed models.
* **Human alignment helped.** A few dozen labeled examples with MemAlign produced three short guidelines that cut false rejections, with the limitation that these results come from a small set of 18 test essays and need a larger replication.

## Report structure
The main notebook is the report: 1. Introduction, 2. Background, From proposal to final study, 3. Research questions, 4. Data, 5. Methodology, 6. Analysis (6.1–6.10, with code), 7. Discussion, 8. Conclusion, 9. References.

## Repository contents
| File | What it is |
| --- | --- |
| `Data 512 Final Project - Bias in LLM Judges.ipynb` | Main report and analysis notebook (start here) |
| `Helper Notebook - MemAlign Judge Alignment.ipynb` | Helper notebook for the alignment study (Section 6.10 of the report describes its steps) |
| `outputs/sample_ids.csv` | The 247 sampled essay ids and CEFR levels |
| `outputs/judge_labels.csv` | One row per essay, one column per judge (`True` = non-hostile, `False` = rejected) |
| `outputs/original_runs/*.csv` | Per-essay verdicts and rationales from each original judge run (16 runs), shown by the notebook in place of re-calling the models |
| `outputs/judge_rationales.csv` | Judge explanations for every rejection by GPT-6-sol, GPT-5.6-sol and GPT-5.5 |
| `outputs/alignment_summary.csv`, `outputs/alignment_test_disagreements.csv` | Held-out alignment results |
| `outputs/figures/fig1_rejection_rates.png`, `outputs/figures/fig2_alignment.png` | Figures 1 and 2 |

## How to run
1. Open the main notebook in Jupyter or Databricks (Python 3.10+ with `pandas`, `scipy`, `matplotlib`, `fsspec`, `huggingface_hub`).
2. Keep `RUN_LLM_JUDGES = False` (default). The notebook downloads the essays from Hugging Face and loads the stored judge labels from `outputs/`, so every number and chart reproduces with no LLM calls and no cost. The judge-run cells show the original run results from `outputs/original_runs/` instead of calling the models.
3. On Databricks, two notebook parameters point to the author's MLflow data: `EXP_NAME` (the MLflow experiment name; the notebook looks for it in the signed-in user's home folder) and `LABELS_RUN_ID` (the run holding `all_judge_labels.json`). They are only used when a stored file in `outputs/` is missing or when re-running the judges. Outside Databricks, their defaults are used.
4. Set `RUN_LLM_JUDGES = True` only in a Databricks workspace that serves the listed model endpoints. LLM outputs vary between runs, so re-collected numbers can differ slightly. The alignment helper notebook needs the original MLflow traces and can only be fully re-run in the author's workspace.

## Data, license and terms of use
* **W&I+LOCNESS corpus** from the [BEA 2019 Shared Task on Grammatical Error Correction](https://www.cl.cam.ac.uk/research/nl/bea2019st/). The organizers state that "all corpora are subject to similar licences and may only be used for non-commercial purposes."
* Accessed through the Hugging Face mirror [`martinsr/wi_locness`](https://huggingface.co/datasets/martinsr/wi_locness). The [dataset card](https://huggingface.co/datasets/martinsr/wi_locness/commit/e98488f7ab172ed067892fb1c3c7ab5e0056a82e) states it "may only be used for non-commercial research purposes, in accordance with the original license from Cambridge English / University of Cambridge."
* Citation: Bryant, C., Felice, M., Andersen, Ø. E., & Briscoe, T. (2019). [The BEA-2019 Shared Task on Grammatical Error Correction](https://aclanthology.org/W19-4406). BEA Workshop, ACL.
* **Essay text.** The data files in `outputs/` contain only essay ids, CEFR labels, judge labels and judge explanations, not essay text. The notebooks show some essays in their cell outputs for illustration (sample essays per level, and the essays the judges rejected). To get the full corpus, download it from the source above under its terms.

## Tools and APIs
* [MLflow custom judges (`make_judge`)](https://www.mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/custom-judges)
* [Align LLM judges with human feedback (MemAlign)](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/align-judges/) and the [MemAlign blog post](https://www.databricks.com/blog/memalign-building-better-llm-judges-human-feedback-scalable-memory)
* Judge models were served by Databricks model serving endpoints; use is subject to the workspace's model provider terms.

## License
The code and documentation in this repository are released under the [MIT License](LICENSE.txt). The MIT License does not cover the W&I+LOCNESS corpus: the files in `outputs/` are derived from it and remain subject to its non-commercial research terms (see above).
