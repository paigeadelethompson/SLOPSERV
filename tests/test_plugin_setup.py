"""Plugin setup integration tests with a minimal fake bot."""

from types import SimpleNamespace

from sqlalchemy.engine import Engine

from sopel_ai import plugin
from sopel_ai.db.migrations import SCHEMA_VERSION, get_schema_version
from sopel_ai.runtime import get_runtime


class FakeSettings:
    def __init__(self) -> None:
        self.sections: dict[str, type[object]] = {}
        self.ai = SimpleNamespace()
        self.core = SimpleNamespace(host="net")

    def define_section(self, name: str, section_class: type[object]) -> None:
        self.sections[name] = section_class
        setattr(self, name, SimpleNamespace())


class FakeDatabase:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine


class FakeBot:
    def __init__(self, engine: Engine) -> None:
        self.settings = FakeSettings()
        self.db = FakeDatabase(engine)
        self.memory: dict[str, object] = {}


def test_setup_defines_section_and_creates_schema(engine: Engine) -> None:
    bot = FakeBot(engine)

    plugin.setup(bot)  # type: ignore[arg-type]

    assert bot.settings.sections["ai"].__name__ == "AISection"
    assert get_schema_version(engine) == SCHEMA_VERSION
    assert get_runtime(bot).network == "net"

    plugin.shutdown(bot)  # type: ignore[arg-type]
    assert bot.memory == {}

    plugin.setup(bot)  # type: ignore[arg-type]
    assert get_schema_version(engine) == SCHEMA_VERSION

    plugin.shutdown(bot)  # type: ignore[arg-type]
    assert bot.memory == {}
