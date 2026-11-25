"""LLM judging for the measures that cannot be scored from audio or string match.

    python -m dyafdb judge runs/my_batch

One call per conversation. The judge reads the anonymised transcript and the
role briefs, and answers a fixed set of questions as JSON. Labels are written to
``<batch>/report/judge_labels.json``, keyed ``task/run_id``.
"""
