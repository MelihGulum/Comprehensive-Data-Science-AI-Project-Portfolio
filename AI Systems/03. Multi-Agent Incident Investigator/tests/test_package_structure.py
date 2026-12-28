from src.data.simulator import load_incident, list_incidents
from src.data.benchmark_cases import list_cases

def test_data_package_is_present_and_importable():
    assert len(list_incidents()) == 4
    assert load_incident("inc_001")["ground_truth_label"] == "bad_deployment"
    assert len(list_cases()) == 12
