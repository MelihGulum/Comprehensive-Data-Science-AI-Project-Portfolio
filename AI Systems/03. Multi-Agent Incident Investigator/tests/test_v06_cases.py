from collections import Counter
from src.data.benchmark_cases import list_cases

def test_balanced_benchmark():
    cases=list_cases()
    assert len(cases)==12
    assert Counter(x["difficulty"] for x in cases)=={"easy":4,"medium":4,"hard":4}
    assert Counter(x["label"] for x in cases)=={
        "bad_deployment":3,"cpu_saturation":3,"downstream_api":3,"consumer_crash":3
    }
