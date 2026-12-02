import pytest

from asl_translator.classifier import DynamicSignClassifier, StaticSignClassifier
from asl_translator.training import train_dynamic, train_static
from tests.synthetic import random_clips, random_static_dataset


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    """Docasny priecinok pre modely natrenovane v testoch."""
    return tmp_path_factory.mktemp("models")


@pytest.fixture(scope="session")
def static_result(models_dir):
    """Natrenuje maly model pismen na syntetickych rukach (raz pre vsetky testy)."""
    return train_static(random_static_dataset(per_class=80), models_dir / "static.npz",
                        epochs=30, batch_size=32, verbose=False)


@pytest.fixture(scope="session")
def dynamic_result(models_dir):
    """Natrenuje maly pohybovy model na syntetickych drahach J, Z a NONE."""
    return train_dynamic(clips=random_clips(per_class=25), out=models_dir / "dynamic.npz",
                         epochs=40, batch_size=16, verbose=False)


@pytest.fixture(scope="session")
def static_clf(static_result):
    """Nacitany staticky klasifikator z natrenovaneho testovacieho modelu."""
    return StaticSignClassifier.load(static_result.model_path)


@pytest.fixture(scope="session")
def dynamic_clf(dynamic_result):
    """Nacitany pohybovy klasifikator z natrenovaneho testovacieho modelu."""
    return DynamicSignClassifier.load(dynamic_result.model_path)
