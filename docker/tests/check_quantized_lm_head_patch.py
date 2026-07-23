import ast
from pathlib import Path


VLLM_ROOT = Path("/opt/vllm")
QWEN_PATH = VLLM_ROOT / "vllm/model_executor/models/qwen3_5.py"
QWEN_MTP_PATH = VLLM_ROOT / "vllm/model_executor/models/qwen3_5_mtp.py"
UTILS_PATH = VLLM_ROOT / "vllm/model_executor/models/utils.py"


def _call_name(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else None


def _assert_quantized_lm_head_support(path: Path) -> None:
    tree = ast.parse(path.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    lm_head_calls = [call for call in calls if _call_name(call) == "ParallelLMHead"]
    assert lm_head_calls, f"ParallelLMHead constructor not found in {path.name}"
    for call in lm_head_calls:
        assert any(
            keyword.arg == "quant_config"
            and isinstance(keyword.value, ast.Attribute)
            and isinstance(keyword.value.value, ast.Name)
            and keyword.value.value.id == "self"
            and keyword.value.attr == "quant_config"
            for keyword in call.keywords
        ), f"ParallelLMHead does not receive self.quant_config in {path.name}"

    loader_calls = [call for call in calls if _call_name(call) == "AutoWeightsLoader"]
    assert loader_calls, f"AutoWeightsLoader call not found in {path.name}"
    for call in loader_calls:
        suffix_keywords = [
            keyword
            for keyword in call.keywords
            if keyword.arg == "ignore_unexpected_suffixes"
        ]
        assert suffix_keywords, (
            f"loader lacks the stale lm_head suffix guard in {path.name}"
        )
        assert any(
            isinstance(node, ast.Constant) and node.value == "lm_head.weight"
            for keyword in suffix_keywords
            for node in ast.walk(keyword.value)
        ), f"loader guard does not target lm_head.weight in {path.name}"


def main() -> None:
    for model_path in (QWEN_PATH, QWEN_MTP_PATH):
        _assert_quantized_lm_head_support(model_path)

    # AutoWeightsLoader resolves real child parameters before consulting the
    # unexpected-weight exception. This preserves ordinary BF16 head loading.
    utils_source = UTILS_PATH.read_text()
    param_branch = utils_source.index("elif child_prefix in child_params:")
    ignore_branch = utils_source.index(
        "can_ignore_module = self._can_ignore_unexpected(prefix + \".\")",
        param_branch,
    )
    assert param_branch < ignore_branch


if __name__ == "__main__":
    main()
