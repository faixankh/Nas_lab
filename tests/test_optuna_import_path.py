def test_optuna_module_path_is_defined():
    try:
        import omninas_lab.search.optuna_study as m
    except Exception as exc:
        # import should not fail even if optuna is absent at runtime
        raise
    assert hasattr(m, "run_optuna_preview")
