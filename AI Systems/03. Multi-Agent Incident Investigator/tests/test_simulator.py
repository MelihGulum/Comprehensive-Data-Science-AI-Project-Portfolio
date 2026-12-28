from src.data.simulator import list_incidents, load_incident

def test_multiple_incidents_exist():
    ids = list_incidents()
    assert len(ids) >= 4
    for incident_id in ids:
        data = load_incident(incident_id)
        assert "ground_truth" in data
        assert "ground_truth_label" in data
