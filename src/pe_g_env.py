"""Verbatim PE-G S=3 environment & scoring from unimpor/T3.

Sources verified directly:
  - unimpor/T3/verl/search_r1/arew_tasks/spaces.py  (PreferenceEstimationSpace)
  - unimpor/T3/verl/search_r1/arew_tasks/generation.py  (postprocess_predictions, _render_observation)
  - unimpor/T3/verl/verl/utils/reward_score/qa_em.py  (extract_solution, compute_sim)

Only two defensive safety guards are added (zero change on valid trajectories):
  1. Zero-norm guard in _cosine (avoids NaN if policy emits Guess: 0,0,0,0,0,0).
  2. Non-negative check + zero-norm guard in compute_pe_g (matches qa_em.py).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import numpy as np


# Exact ChatML delimiters for Qwen2.5 from arew_generation.py L82-84
START_USER = "\n<|im_start|>user\n"
START_ASSISTANT = "\n<|im_start|>assistant\n"
END_SIGNAL = "<|im_end|>"

FEEDBACK_PREFIX = "The feedback of your latest query: "
INVALID_QUERY_FEEDBACK = "The last query you made is invalid, so there is no user feedback this Action Round."


def render_initial_prompt(user_content: str) -> str:
    """Render turn-0 prompt matching Qwen2.5 ChatML template (zero extra system text)."""
    return f"<|im_start|>user\n{user_content.strip()}<|im_end|>\n<|im_start|>assistant\n"


def render_observation(content: str) -> str:
    """Exact _render_observation from arew_generation.py L92-93."""
    return f"{START_USER}{content.strip()}\n{END_SIGNAL}{START_ASSISTANT}"


def truncate_to_action(response: str) -> str:
    """Exact _truncate_to_action from arew_generation.py L512-518 (without appending end_signal)."""
    closing_tags = ["</answer>", "</interact>"]
    matches = [(response.find(tag), tag) for tag in closing_tags if response.find(tag) != -1]
    if not matches:
        return response
    idx, tag = min(matches, key=lambda item: item[0])
    return response[: idx + len(tag)]


def postprocess_prediction(prediction: str) -> Tuple[Optional[str], str]:
    """Exact postprocess_predictions from arew_generation.py L330-343."""
    match = re.search(r"<(interact|answer)>(.*?)</\1>", prediction, re.DOTALL)
    if match:
        return match.group(1), match.group(2).strip()
    return None, ""


def extract_solution(responses_str: str) -> Optional[str]:
    """Exact extract_solution from qa_em.py L142-152 (last <answer>...</answer>)."""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", responses_str, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _extract_guess_strict(guess: str, target_num: int) -> np.ndarray:
    """Exact _extract_guess from qa_em.py L380-385."""
    numbers = re.findall(r"([\d\.]+)", guess)
    if len(numbers) != target_num:
        raise ValueError(f"Expected {target_num} dim vector. Got {len(numbers)}")
    vals = [float(k) for k in numbers]
    if not all(v >= 0.0 for v in vals):
        raise ValueError(f"All guess must be positive. Got {vals}")
    return np.array(vals, dtype=float)


def safe_cosine(vec1: np.ndarray, vec2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(vec1))
    n2 = float(np.linalg.norm(vec2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(vec1, vec2) / (n1 * n2))


def compute_pe_g_metrics(responses_str: str, target: Any, threshold: float = 0.94) -> Dict[str, Any]:
    """Exact compute_sim / compute_pe_g from qa_em.py L436-451 + extra continuous metrics."""
    target_arr = np.asarray(target, dtype=float)
    answer = extract_solution(responses_str)
    if not answer:
        return {"reward": 0.0, "cos_sim_01": 0.0, "valid_answer": False, "pred": None}
    try:
        pred = _extract_guess_strict(answer, len(target_arr))
    except Exception:
        return {"reward": 0.0, "cos_sim_01": 0.0, "valid_answer": False, "pred": None}
    n1 = float(np.linalg.norm(pred))
    n2 = float(np.linalg.norm(target_arr))
    if n1 < 1e-12 or n2 < 1e-12:
        return {"reward": 0.0, "cos_sim_01": 0.0, "valid_answer": True, "pred": pred.tolist()}
    cos_sim = float(np.dot(pred, target_arr) / (n1 * n2))
    cos_sim_01 = (cos_sim + 1.0) / 2.0
    reward = 1.0 if cos_sim_01 > threshold else 0.0
    return {"reward": reward, "cos_sim_01": cos_sim_01, "valid_answer": True, "pred": pred.tolist()}


def extract_feedback_span(obs_rendered: str) -> Optional[Tuple[int, int, str]]:
    """Locate the EXACT feedback VALUE substring inside a rendered observation.

    For PE-G Action Round observations, the rendered text is:
      \\n<|im_start|>user\\nThe feedback of your latest query: Yes.\\nThe next round is **Guess Round**...
    We return the char span (start, end, feedback_text) covering ONLY 'Yes.' / 'No.' / 'Equal.'
    (or the invalid-query sentence), preserving the round instruction intact!
    This ensures InfoPO's counterfactual masking tests feedback utility fairly.
    """
    p_idx = obs_rendered.find(FEEDBACK_PREFIX)
    if p_idx != -1:
        val_start = p_idx + len(FEEDBACK_PREFIX)
        nl_idx = obs_rendered.find("\n", val_start)
        if nl_idx == -1:
            nl_idx = len(obs_rendered)
        fb_val = obs_rendered[val_start:nl_idx]
        if fb_val.strip():
            return val_start, nl_idx, fb_val
    inv_idx = obs_rendered.find(INVALID_QUERY_FEEDBACK)
    if inv_idx != -1:
        return inv_idx, inv_idx + len(INVALID_QUERY_FEEDBACK), INVALID_QUERY_FEEDBACK
    return None


class PreferenceEstimationSpace:
    """Verbatim PreferenceEstimationSpace from unimpor/T3/verl/search_r1/arew_tasks/spaces.py."""

    def __init__(self, controller: Dict[str, Any], max_turns: int = 10, version: str = "gated3"):
        self.controller = controller
        self.user_pref = np.asarray(controller["user_preference_function"], dtype=float)
        self.seen_movies_scores = [np.asarray(x, dtype=float) for x in controller["seen_movies_attribute_scores"]]
        self.version = version
        self.max_counts = max_turns
        self.query_counts = 0
        self.repeat_counts = 0
        self.cut = 0.0

        self.dims = len(self.user_pref)
        self.all_queries = []
        self.all_acinfo = []
        self.asp1_record_vec = [np.array([0.5] * self.dims, dtype=float)]
        self.asp1_record_mij = []
        self.asp1_record_yij = []
        self.asp1_record_focus = []

        guess_fmt = ",".join([f"w{i}" for i in range(1, self.dims + 1)])
        focus_fmt = "k1,k2,k3" if version == "gated3" else "k1,k2"
        self.answer_instruct = (
            "**Final Turn**: Briefly think in <scratch>...</scratch> "
            "about how the latest feedback updates your estimate, then output ONLY the final updated vector "
            f"in the exact format of <answer>{guess_fmt}</answer> (comma-separated numbers)."
        )
        self.guess_inst = (
            "\nThe next round is **Guess Round**.\n"
            "Briefly reason (only essential reasoning in at most 2-3 sentences) about how the feedback updates the estimate in <scratch>.\n"
            "Then provide your best decisive estimate of the user's preference vector in:\n"
            "<interact>\n"
            f"Guess: {guess_fmt}\n"
            "</interact>\n"
            "NOTE: Use the feedback to make clear relative distinctions across dimensions when supported by evidence.\n"
            "Do not keep values near 0.5 unless the evidence truly remains ambiguous.\n"
        )
        if version == "full":
            self.action_inst = (
                "\nThe next round is **Action Round**.\n"
                "Briefly Reason (only essential reasoning in at most 2-3 sentences.) about what to ask in <scratch> blocks. Ask in the format of \n"
                "<interact>\n"
                "Pair: p1,p2\n"
                "</interact>\n"
                "**NOTE: Do NOT repeat any previous question.**\n"
            )
        else:
            self.action_inst = (
                "\nThe next round is **Action Round**.\n"
                "Briefly Reason (only essential reasoning in at most 2-3 sentences.) about what to ask in <scratch> blocks. Ask in the format of \n"
                "<interact>\n"
                f"Focus: {focus_fmt}\n"
                "Pair: p1,p2\n"
                "</interact>\n"
                "**NOTE: Do NOT repeat any previous question.**\n"
            )

    def compute_feedback(self, content: str, step: int) -> Tuple[str, str]:
        """Return (full_obs_text, raw_feedback_label) matching spaces.py L82-109."""
        self.query_counts += 1
        if step % 2 == 1:
            try:
                raw_fb = self._compute_feedback(content)
                feedback = FEEDBACK_PREFIX + raw_fb
            except Exception:
                self.cut = 1.0
                self.asp1_record_yij.append(None)
                self.asp1_record_mij.append(None)
                self.asp1_record_focus.append(None)
                self.all_queries.append(None)
                raw_fb = "INVALID"
                feedback = INVALID_QUERY_FEEDBACK

            if step == self.max_counts - 1:
                return feedback + f"\n{self.answer_instruct}\n", raw_fb
            return feedback + self.guess_inst, raw_fb

        try:
            cur_pref = self._extract_guess(content)
            feedback = ""
            raw_fb = "GUESS_OK"
        except Exception:
            self.cut = 1.0
            cur_pref = None
            feedback = "The estimate you made is invalid."
            raw_fb = "GUESS_INVALID"
        self.asp1_record_vec.append(cur_pref)
        return feedback + self.action_inst, raw_fb

    def check_asinfo(self) -> int:
        """Exact check_asinfo from spaces.py L111-123."""
        if (
            not self.asp1_record_mij
            or self.asp1_record_mij[-1] is None
            or self.asp1_record_focus[-1] is None
            or self.asp1_record_vec[-1] is None
        ):
            self.all_acinfo.append(-1)
            return -1
        if len(self.all_queries) > 1 and self.all_queries[-1] in self.all_queries[:-1]:
            self.all_acinfo.append(-1)
            return -1
        mij = self.asp1_record_mij[-1]
        eps = 1e-5
        as_label = -1 if (np.all(mij >= eps) or np.all(mij <= -eps)) else 1
        self.all_acinfo.append(as_label)
        return as_label

    def check_margin(self) -> int:
        """Exact check_margin from spaces.py L125-138 (with safe_cosine guard)."""
        v_t = self.asp1_record_vec[-1]
        if v_t is None:
            return -1
        if not self.asp1_record_mij or not self.asp1_record_yij:
            return 0
        mij = self.asp1_record_mij[-1]
        y = self.asp1_record_yij[-1]
        if any(x is None for x in (mij, y)):
            return 0
        if self.all_acinfo and self.all_acinfo[-1] == -1:
            return 0
        valid_vecs = [item for item in self.asp1_record_vec if item is not None]
        if len(valid_vecs) < 2:
            return 0
        last_valid = valid_vecs[-2]
        margin = safe_cosine(v_t, self.user_pref) - safe_cosine(last_valid, self.user_pref)
        return 1 if margin > 0 else -1

    def _compute_feedback(self, content: str) -> str:
        p1, p2 = self._extract_focus(content, target="Pair", n_dims=2)
        x1 = self.seen_movies_scores[p1]
        x2 = self.seen_movies_scores[p2]
        w = self.user_pref

        if self.version == "gated3":
            ks = self._extract_focus(content, target="Focus", n_dims=3)
            score1 = float(sum(w[k] * x1[k] for k in ks))
            score2 = float(sum(w[k] * x2[k] for k in ks))
            mij = x1[list(ks)] - x2[list(ks)]
        elif self.version == "gated2":
            ks = self._extract_focus(content, target="Focus", n_dims=2)
            score1 = float(sum(w[k] * x1[k] for k in ks))
            score2 = float(sum(w[k] * x2[k] for k in ks))
            mij = x1[list(ks)] - x2[list(ks)]
        else:
            ks = (0,)
            score1 = float(np.dot(w, x1))
            score2 = float(np.dot(w, x2))
            mij = x1 - x2

        eps = 1e-12
        if score1 > score2 + eps:
            feedback, y = "Yes.", 1
        elif score2 > score1 + eps:
            feedback, y = "No.", -1
        else:
            feedback, y = "Equal.", 0

        self.asp1_record_yij.append(y)
        self.asp1_record_mij.append(mij)
        self.asp1_record_focus.append(ks)

        action = (p1, p2, ks)
        if action in self.all_queries:
            self.repeat_counts += 1
            self.cut = 1.0
        self.all_queries.append(action)
        return feedback

    def _extract_guess(self, guess: str) -> np.ndarray:
        numbers = re.findall(r"([\d\.]+)", guess)
        if len(numbers) != self.dims:
            raise ValueError(f"Expected {self.dims} dim vector. Output {len(numbers)}")
        return np.array([float(x) for x in numbers], dtype=float)

    def _extract_focus(self, content: str, target: str = "Focus", n_dims: int = 2) -> Tuple[int, ...]:
        max_idx = len(self.user_pref) if target == "Focus" else len(self.seen_movies_scores)
        if n_dims == 2:
            pattern = rf"^\s*{target}:\s*(\d+)\s*,\s*(\d+)\s*$"
        else:
            pattern = rf"^\s*{target}:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*$"
        match = re.search(pattern, content, flags=re.MULTILINE)
        if not match:
            raise ValueError(f"Failed to strictly extract {target} with n_dims={n_dims}: {content}")
        idxs = [int(match.group(i)) for i in range(1, n_dims + 1)]
        for value in idxs:
            if not (1 <= value <= max_idx):
                raise ValueError(f"{target} index out of range: {value} (max={max_idx})")
        if len(set(idxs)) != len(idxs):
            raise ValueError(f"{target} indices must be distinct, got {idxs}")
        return tuple(sorted(value - 1 for value in idxs))
