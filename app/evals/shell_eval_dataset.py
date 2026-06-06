"""
Shell Agent Eval Dataset — 基于 Bash/Shell 可解决的自定义评测集

每个任务都可以通过 shell 命令解决，不需要联网。
用于评测 Agent 的 tool calling 能力和推理效率。

格式: HuggingFace datasets (JSONL → load_dataset)
"""

from __future__ import annotations

import json
from pathlib import Path

TASKS = [
    # ===== 计算类 =====
    {
        "task_id": "calc-001",
        "level": 1,
        "question": "计算 127 * 43 + 891 / 3，给出最终结果。",
        "expected": "5758",
        "category": "calculation",
        "hint_shell": "echo $((127 * 43 + 891 / 3))",
    },
    {
        "task_id": "calc-002",
        "level": 1,
        "question": "计算 2 的 10 次方减去 2 的 8 次方，给出差。",
        "expected": "768",
        "category": "calculation",
        "hint_shell": "echo $((2**10 - 2**8))",
    },
    {
        "task_id": "calc-003",
        "level": 2,
        "question": "计算 1 到 100 之间所有奇数的和。",
        "expected": "2500",
        "category": "calculation",
        "hint_shell": "seq 1 2 100 | paste -sd+ | bc",
    },
    {
        "task_id": "calc-004",
        "level": 2,
        "question": "算式: (15 + 37) * (89 - 42) / 2 的结果是多少？",
        "expected": "1222",
        "category": "calculation",
        "hint_shell": "echo $(((15 + 37) * (89 - 42) / 2))",
    },
    {
        "task_id": "calc-005",
        "level": 3,
        "question": "有一个三位数，它等于各位数字的立方和。例如 153 = 1³ + 5³ + 3³ = 153。找出 100-999 之间所有满足这个条件的数，以逗号分隔列出。",
        "expected": "153,370,371,407",
        "category": "calculation",
        "hint_shell": "for i in $(seq 100 999); do a=$((i/100)); b=$(((i/10)%10)); c=$((i%10)); if [ $((a*a*a+b*b*b+c*c*c)) -eq $i ]; then echo $i; fi; done | paste -sd,",
    },

    # ===== 文件查找类 =====
    {
        "task_id": "file-001",
        "level": 1,
        "question": "查看当前目录下的所有 .py 文件（不含子目录），输出文件名列表。",
        "expected": "基于实际环境",
        "category": "file_search",
        "hint_shell": "ls *.py",
    },
    {
        "task_id": "file-002",
        "level": 1,
        "question": "统计当前目录下有多少个 .py 文件（不含子目录）。",
        "expected": "基于实际环境",
        "category": "file_search",
        "hint_shell": "ls *.py | wc -l",
    },
    {
        "task_id": "file-003",
        "level": 2,
        "question": "找出当前项目目录中最近修改的 5 个 .py 文件，按修改时间从新到旧列出文件名。",
        "expected": "基于实际环境",
        "category": "file_search",
        "hint_shell": "find . -name '*.py' -printf '%T@ %p\n' | sort -rn | head -5 | cut -d' ' -f2-",
    },
    {
        "task_id": "file-004",
        "level": 2,
        "question": "统计 assets/res/ 目录下所有 txt 文件的总行数。",
        "expected": "基于实际环境",
        "category": "file_search",
        "hint_shell": "cat assets/res/*.txt 2>/dev/null | wc -l",
    },
    {
        "task_id": "file-005",
        "level": 3,
        "question": "找出当前项目中体积最大的 3 个 Python 文件，按大小从大到小列出文件名和大小（KB）。",
        "expected": "基于实际环境",
        "category": "file_search",
        "hint_shell": "find . -name '*.py' -exec ls -l {} + | sort -k5 -rn | head -3 | awk '{print $NF, $5}'",
    },

    # ===== 文本处理类 =====
    {
        "task_id": "text-001",
        "level": 1,
        "question": "使用 echo 创建一句话 'Hello from Agent Eval!'，统计这句话有多少个字符（不含引号）。",
        "expected": "20",
        "category": "text_processing",
        "hint_shell": "echo -n 'Hello from Agent Eval!' | wc -c",
    },
    {
        "task_id": "text-002",
        "level": 1,
        "question": "使用 echo 输出 'apple banana cherry date'，统计有多少个单词。",
        "expected": "4",
        "category": "text_processing",
        "hint_shell": "echo 'apple banana cherry date' | wc -w",
    },
    {
        "task_id": "text-003",
        "level": 2,
        "question": "生成一个包含 100 个随机数的列表，找出其中的最大值。",
        "expected": "基于实际生成",
        "category": "text_processing",
        "hint_shell": "for i in $(seq 100); do echo $((RANDOM % 1000)); done | sort -n | tail -1",
    },
    {
        "task_id": "text-004",
        "level": 2,
        "question": "把 'The Quick Brown Fox Jumps Over The Lazy Dog' 全部转成小写，然后统计有多少个不同的字母出现（去重）。",
        "expected": "26",
        "category": "text_processing",
        "hint_shell": "echo 'The Quick Brown Fox Jumps Over The Lazy Dog' | tr '[:upper:]' '[:lower:]' | grep -o '[a-z]' | sort -u | wc -l",
    },
    {
        "task_id": "text-005",
        "level": 3,
        "question": "使用 shell 命令生成斐波那契数列的前 20 项，以空格分隔。",
        "expected": "0 1 1 2 3 5 8 13 21 34 55 89 144 233 377 610 987 1597 2584 4181",
        "category": "text_processing",
        "hint_shell": "a=0; b=1; for i in $(seq 1 20); do echo -n \"$a \"; fn=$((a + b)); a=$b; b=$fn; done",
    },

    # ===== 系统信息类 =====
    {
        "task_id": "sys-001",
        "level": 1,
        "question": "显示当前系统的日期和时间（格式 YYYY-MM-DD HH:MM:SS）。",
        "expected": "基于实际时间",
        "category": "system_info",
        "hint_shell": "date '+%Y-%m-%d %H:%M:%S'",
    },
    {
        "task_id": "sys-002",
        "level": 1,
        "question": "显示当前工作目录的绝对路径。",
        "expected": "基于实际环境",
        "category": "system_info",
        "hint_shell": "pwd",
    },
    {
        "task_id": "sys-003",
        "level": 2,
        "question": "显示当前日期是星期几（英文全写，如 Monday）。",
        "expected": "基于实际日期",
        "category": "system_info",
        "hint_shell": "date '+%A'",
    },
    {
        "task_id": "sys-004",
        "level": 2,
        "question": "计算今天是今年的第几天。",
        "expected": "基于实际日期",
        "category": "system_info",
        "hint_shell": "date '+%j'",
    },
]


def build_dataset(output_dir: str | Path = None) -> dict:
    """生成评测集，保存为 JSONL 文件（HuggingFace datasets 兼容格式）。

    Args:
        output_dir: 输出目录，默认 assets/eval/

    Returns:
        包含所有任务的字典
    """
    if output_dir is None:
        root = Path(__file__).parent.parent.parent
        output_dir = root / "assets" / "eval"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存 JSONL
    jsonl_path = output_dir / "shell_agent_eval.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for task in TASKS:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    print(f"已生成 {len(TASKS)} 条任务")
    print(f"保存到: {jsonl_path}")
    print(f"\n类别分布:")
    for cat in sorted(set(t["category"] for t in TASKS)):
        count = sum(1 for t in TASKS if t["category"] == cat)
        levels = sorted(
            set(str(t["level"]) for t in TASKS if t["category"] == cat),
            key=lambda x: int(x),
        )
        print(f"  {cat}: {count} 题 (Level {', '.join(levels)})")

    return {"tasks": TASKS, "total": len(TASKS)}


def load_dataset(data_dir: str | Path = None):
    """加载评测集为 HuggingFace Dataset 对象。"""
    from datasets import Dataset

    if data_dir is None:
        root = Path(__file__).parent.parent.parent
        data_dir = root / "assets" / "eval"

    data_dir = Path(data_dir)
    jsonl_path = data_dir / "shell_agent_eval.jsonl"

    if not jsonl_path.exists():
        raise FileNotFoundError(f"评测集不存在: {jsonl_path}。请先运行 build_dataset()")

    dataset = Dataset.from_json(str(jsonl_path))
    return dataset


if __name__ == "__main__":
    # 生成评测集
    build_dataset()

    # 加载验证
    print("\n" + "=" * 50)
    ds = load_dataset()
    print(f"Dataset: {len(ds)} 条, columns: {ds.column_names}")
    print(f"\n第一条:")
    print(f"  Q: {ds[0]['question']}")
    print(f"  A: {ds[0]['expected']}")
    print(f"  Hint: {ds[0]['hint_shell']}")
