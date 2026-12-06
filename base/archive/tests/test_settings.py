from pathlib import Path

from horilab_archive.settings import Settings


def test_settings_come_from_the_file_and_passwords_stay_out_of_repr(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.env"
    path.write_text(
        "# 주석\n"
        "PIPELINE_HOST=nas.local\n"
        "POSTGRES_PORT=6000\n"
        "POSTGRES_PASSWORD=pw0\n"
        "HORILAB_DB_PASSWORD=pw1\n"
        "MLFLOW_DB_PASSWORD=pw2\n"
        "\n"
        "WORKER_NAME=laptop\n"
        "WORKER_GPU_MEM_GB=4\n",
        encoding="utf-8",
    )
    settings = Settings.load(path)
    assert (settings.host, settings.postgres_port, settings.mlflow_port) == (
        "nas.local",
        6000,
        5555,
    )
    assert settings.passwords == {"postgres": "pw0", "horilab": "pw1", "mlflow": "pw2"}
    assert settings.worker == {"name": "laptop", "gpu_mem_gb": "4"}
    assert "pw1" not in repr(settings)
    assert settings.conninfo()["dbname"] == "horilab"
    assert settings.conninfo("mlflow")["password"] == "pw2"
    # 비밀번호를 그대로 달라는 서버(집 밖 네트워크의 같은 주소)에는 붙지 않는다
    assert settings.conninfo()["require_auth"] == "scram-sha-256"
    assert settings.mlflow_uri == "http://nas.local:5555"
