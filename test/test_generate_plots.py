from scripts.generate_plots import plot_confusion_matrix, plot_feature_importance


def test_plot_functions_create_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    plot_confusion_matrix()
    plot_feature_importance()

    assert (tmp_path / "results" / "confusion_matrix.png").is_file()
    assert (tmp_path / "results" / "feature_importance.png").is_file()
