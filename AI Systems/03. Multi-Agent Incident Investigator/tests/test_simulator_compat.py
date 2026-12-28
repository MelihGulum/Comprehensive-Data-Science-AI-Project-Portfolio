from src.data.simulator import load_incident, list_incidents

def test_default_incident_is_inc_001():
    assert load_incident() == load_incident("inc_001")

def test_ground_truth_backward_compatibility():
    for incident_id in list_incidents():
        item = load_incident(incident_id)
        assert item["ground_truth"] == item["ground_truth_label"]
