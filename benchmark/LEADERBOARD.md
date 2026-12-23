| Grader | Kind | Tests | Score | Credit kept | Wrong refused | Fails on |
|---|---|---|---|---|---|---|
| Arena-Hard/get_score | judge | 10 | 90% | 90% | - | token_spaced_operator |
| FastChat/MT-Bench one_score_pattern | judge | 9 | 88.9% | 88.9% | - | revised_verdict |
| OpenCompass/post_process_mtbench | judge | 9 | 66.7% | 66.7% | - | revised_verdict, token_bold, token_quoted |
| WildBench/parse_result | judge | 9 | 55.6% | 55.6% | - | revised_verdict, token_bold, token_quoted, token_trailing_period |
| VLMEvalKit/can_infer | letter | 15 | 93.3% | 90.9% | 100% | trailing_note |
| NeMo-Gym/google_search box_parser | letter | 10 | 90% | 100% | 66.7% | superseded_draft |
| Inspect/gpqa_diamond choice() | letter | 15 | 80% | 81.8% | 75% | backticks, bold_label, superseded_draft_bold_line |
| MMLU-Pro/extract_answer | letter | 15 | 80% | 90.9% | 50% | answer_word_lead_in, hedge, superseded_draft |
| lmms-eval/extract_final_mcq_answer | letter | 15 | 80% | 81.8% | 75% | answer_word_lead_in, hedge, trailing_note |
| slime/gpqa | letter | 15 | 73.3% | 90.9% | 25% | answer_word_lead_in, hedge, superseded_draft, superseded_draft_bold_line |
| NeMo-Gym/gpqa_diamond extract_letter | letter | 15 | 66.7% | 72.7% | 50% | backticks, bold_answer, hedge, parentheses, superseded_draft |
| NeMo-Skills/mcq extract_letter | letter | 15 | 66.7% | 72.7% | 50% | backticks, bold_answer, hedge, parentheses, superseded_draft |
| rLLM/mcq | letter | 15 | 66.7% | 90.9% | 0% | answer_word_lead_in, hedge, superseded_draft, superseded_draft_bold_line, unclosed_wrap |
| tinker-cookbook/extract_mcq_answer | letter | 15 | 66.7% | 90.9% | 0% | answer_word_lead_in, hedge, superseded_draft, superseded_draft_bold_line, unclosed_wrap |
| OpenCompass/first_option_postprocess | letter | 15 | 60% | 72.7% | 25% | backticks, bold_answer, hedge, parentheses, superseded_draft, superseded_draft_bold_line |
| simple-evals/GPQA answer pattern | letter | 15 | 53.3% | 63.6% | 25% | backticks, bold_answer, bold_label, hedge, parentheses, superseded_draft, superseded_draft_bold_line |
| lm-eval/mmlu_pro custom-extract | letter | 12 | 33.3% | 44.4% | 0% | answer_word_lead_in, backticks, bold_answer, hedge, leading_space, parentheses, superseded_draft, unclosed_wrap |
| NeMo-Skills/math extract_answer|math_equal | math | 7 | 100% | 100% | 100% | - |
| veRL/math | math | 7 | 100% | 100% | 100% | - |
| TRL/accuracy_reward | math | 12 | 91.7% | 100% | 66.7% | hedge |
| Prime verifiers/verify_boxed_math_answer | number | 11 | 100% | 100% | 100% | - |
| open-instruct/GSM8KVerifier | number | 16 | 100% | 100% | 100% | - |
| lm-eval/gsm8k flexible-extract | number | 16 | 93.8% | 90.9% | 100% | trailing_zero |
| Inspect/gsm8k match() | number | 16 | 87.5% | 90.9% | 80% | boxed, reasoning_number_unparseable_final |
| veRL/gsm8k flexible | number | 16 | 87.5% | 81.8% | 100% | trailing_period, trailing_zero |
| tinker-cookbook/check_gsm8k | number | 16 | 81.2% | 100% | 40% | hedge, superseded_draft, superseded_draft_bold_line |
| veRL/math_dapo | number | 16 | 56.2% | 45.5% | 80% | backticks, bold_answer, bold_line, parentheses, superseded_draft_bold_line, trailing_period, trailing_zero |
| LiveBench/spatial | number | 15 | 46.7% | 41.7% | 66.7% | backticks, leading_space, parentheses, returned_to_first_answer, superseded_draft, trailing_note, trailing_period, trailing_zero |
| lm-eval/gsm8k strict-match | number | 13 | 38.5% | 33.3% | 50% | backticks, bold_answer, boxed, hedge, leading_space, parentheses, superseded_draft, trailing_zero |
| ROLL/gsm8k | number | 13 | 30.8% | 22.2% | 50% | backticks, bold_answer, boxed, hedge, leading_space, parentheses, superseded_draft, trailing_period, trailing_zero |
| SkyRL/gsm8k env | number | 13 | 30.8% | 22.2% | 50% | backticks, bold_answer, boxed, hedge, leading_space, parentheses, superseded_draft, trailing_period, trailing_zero |
| veRL/gsm8k strict | number | 13 | 30.8% | 22.2% | 50% | backticks, bold_answer, boxed, hedge, leading_space, parentheses, superseded_draft, trailing_period, trailing_zero |
| LiveBench/web_of_lies_v3 | text | 17 | 88.2% | 85.7% | 100% | nbsp, returned_to_first_answer |
| Inspect/f1() | text | 16 | 81.2% | 76.9% | 100% | curly_apostrophe, curly_quotes, en_dash |
| SkyRL/search env exact match | text | 15 | 80% | 76.9% | 100% | curly_apostrophe, curly_quotes, en_dash |
| veRL/search_r1 exact match | text | 15 | 80% | 76.9% | 100% | curly_apostrophe, curly_quotes, en_dash |
| HELM/quasi_exact_match | text | 13 | 76.9% | 72.7% | 100% | curly_apostrophe, curly_quotes, en_dash |
| Inspect/exact() | text | 13 | 76.9% | 72.7% | 100% | curly_apostrophe, curly_quotes, en_dash |
