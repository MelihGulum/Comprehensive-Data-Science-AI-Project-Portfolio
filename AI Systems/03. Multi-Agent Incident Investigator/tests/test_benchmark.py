from src.benchmark import correct, route_scores

def test_ground_truth_matcher():
    assert correct("cpu_saturation", "Root cause is CPU saturation.")
    assert not correct("downstream_api", "CPU saturation.")

def test_route_metrics():
    p,r,f1,exact=route_scores({"logs","metrics"},{"logs","metrics"})
    assert (p,r,f1,exact)==(1.0,1.0,1.0,True)
    p,r,f1,exact=route_scores({"logs","metrics"},{"logs","pipeline"})
    assert p==0.5 and r==0.5 and exact is False
