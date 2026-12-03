"""Tests for discovery configuration and typed structures."""
import pytest


class TestDiscoveryDefaults:
    """Tests for default discovery configuration values."""

    def test_discovery_disabled_by_default(self, tmp_path):
        """Discovery must be disabled by default to preserve existing behavior."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        import yaml
        from retrieve import load_config
        
        config = load_config(str(tmp_path / "config.yaml"))
        
        # Discovery config should exist with enabled=False
        discovery = config.get("retrieval", {}).get("discovery", {})
        assert discovery.get("enabled", True) is False, \
            "Discovery must be disabled by default"

    def test_default_candidate_passages(self, tmp_path):
        """Default candidate_passages should be 200."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import get_discovery_config
        
        config = get_discovery_config(str(tmp_path / "config.yaml"))
        assert config["candidate_passages"] == 200

    def test_default_max_schemes(self, tmp_path):
        """Default max_schemes should be 10."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import get_discovery_config
        
        config = get_discovery_config(str(tmp_path / "config.yaml"))
        assert config["max_schemes"] == 10

    def test_default_passages_per_scheme(self, tmp_path):
        """Default passages_per_scheme should be 2."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import get_discovery_config
        
        config = get_discovery_config(str(tmp_path / "config.yaml"))
        assert config["passages_per_scheme"] == 2

    def test_default_min_schemes(self, tmp_path):
        """Default min_schemes should be 5."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import get_discovery_config
        
        config = get_discovery_config(str(tmp_path / "config.yaml"))
        assert config["min_schemes"] == 5

    def test_default_max_context_chars(self, tmp_path):
        """Default max_context_chars should be 8000."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import get_discovery_config
        
        config = get_discovery_config(str(tmp_path / "config.yaml"))
        assert config["max_context_chars"] == 8000


class TestDiscoveryConfigValidation:
    """Tests for discovery configuration validation."""

    def test_enabled_must_be_boolean(self, tmp_path):
        """enabled must be a boolean value."""
        from conftest import write_artifact_set
        import yaml
        
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        # Non-boolean enabled should raise
        with pytest.raises(DiscoveryConfigError, match="enabled"):
            validate_discovery_config({"enabled": "yes"})

    def test_candidate_passages_must_be_positive_integer(self, tmp_path):
        """candidate_passages must be a positive integer."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="candidate_passages"):
            validate_discovery_config({"candidate_passages": 0})
        
        with pytest.raises(DiscoveryConfigError, match="candidate_passages"):
            validate_discovery_config({"candidate_passages": -1})
        
        with pytest.raises(DiscoveryConfigError, match="candidate_passages"):
            validate_discovery_config({"candidate_passages": 1.5})

    def test_max_schemes_must_be_at_least_one(self, tmp_path):
        """max_schemes must be >= 1."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="max_schemes"):
            validate_discovery_config({"max_schemes": 0})
        
        with pytest.raises(DiscoveryConfigError, match="max_schemes"):
            validate_discovery_config({"max_schemes": -5})

    def test_passages_per_scheme_must_be_at_least_one(self, tmp_path):
        """passages_per_scheme must be >= 1."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="passages_per_scheme"):
            validate_discovery_config({"passages_per_scheme": 0})
        
        with pytest.raises(DiscoveryConfigError, match="passages_per_scheme"):
            validate_discovery_config({"passages_per_scheme": -1})

    def test_min_schemes_must_be_non_negative(self, tmp_path):
        """min_schemes must be >= 0."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="min_schemes"):
            validate_discovery_config({"min_schemes": -1})

    def test_min_schemes_cannot_exceed_max_schemes(self, tmp_path):
        """min_schemes must be <= max_schemes."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="min_schemes.*max_schemes"):
            validate_discovery_config({"min_schemes": 10, "max_schemes": 5})

    def test_max_context_chars_must_be_positive_integer(self, tmp_path):
        """max_context_chars must be a positive integer."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config, DiscoveryConfigError
        
        with pytest.raises(DiscoveryConfigError, match="max_context_chars"):
            validate_discovery_config({"max_context_chars": 0})
        
        with pytest.raises(DiscoveryConfigError, match="max_context_chars"):
            validate_discovery_config({"max_context_chars": -100})

    def test_valid_config_passes_validation(self, tmp_path):
        """A valid config should pass validation without errors."""
        from conftest import write_artifact_set
        write_artifact_set(tmp_path)
        
        from discovery import validate_discovery_config
        
        # Should not raise
        result = validate_discovery_config({
            "enabled": False,
            "candidate_passages": 200,
            "max_schemes": 10,
            "passages_per_scheme": 2,
            "min_schemes": 5,
            "max_context_chars": 8000,
        })
        assert result is True


class TestDiscoveryConfigOverrides:
    """Tests for valid configuration overrides."""

    def test_enabled_can_be_true(self, tmp_path):
        """enabled can be set to True explicitly."""
        from conftest import write_artifact_set
        import yaml
        
        write_artifact_set(tmp_path)
        
        # Update config with discovery enabled
        config_path = tmp_path / "config.yaml"
        import yaml
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config.setdefault("retrieval", {})["discovery"] = {
            "enabled": True,
            "candidate_passages": 300,
        }
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        from discovery import get_discovery_config
        
        discovery = get_discovery_config(str(config_path))
        assert discovery["enabled"] is True
        assert discovery["candidate_passages"] == 300

    def test_custom_candidate_passages(self, tmp_path):
        """candidate_passages can be customized."""
        from conftest import write_artifact_set
        import yaml
        
        write_artifact_set(tmp_path)
        
        config_path = tmp_path / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config.setdefault("retrieval", {})["discovery"] = {
            "candidate_passages": 500,
        }
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        from discovery import get_discovery_config
        
        discovery = get_discovery_config(str(config_path))
        assert discovery["candidate_passages"] == 500

    def test_min_schemes_can_equal_max_schemes(self, tmp_path):
        """min_schemes can equal max_schemes (edge case)."""
        from conftest import write_artifact_set
        import yaml
        
        write_artifact_set(tmp_path)
        
        config_path = tmp_path / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config.setdefault("retrieval", {})["discovery"] = {
            "min_schemes": 10,
            "max_schemes": 10,
        }
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        
        from discovery import get_discovery_config, validate_discovery_config
        
        # Should not raise
        validate_discovery_config(get_discovery_config(str(config_path)))


class TestDiscoveredSchemeDataclass:
    """Tests for DiscoveredScheme typed structure."""

    def test_discovered_scheme_has_required_fields(self):
        """DiscoveredScheme must have all required fields."""
        from discovery import DiscoveredScheme
        from datetime import date
        
        scheme = DiscoveredScheme(
            slug="pm-kisan",
            scheme="PM Kisan Samman Nidhi",
            state="Central",
            level="Central",
            score=0.85,
            passages=[{"text": "passage1", "section": "Benefits"}],
            sections=["Benefits", "Eligibility"],
            url="https://example.test/pm-kisan",
            retrieved=date(2026, 12, 3),
        )
        
        assert scheme.slug == "pm-kisan"
        assert scheme.scheme == "PM Kisan Samman Nidhi"
        assert scheme.state == "Central"
        assert scheme.level == "Central"
        assert scheme.score == 0.85
        assert len(scheme.passages) == 1
        assert scheme.sections == ["Benefits", "Eligibility"]
        assert scheme.url == "https://example.test/pm-kisan"
        assert str(scheme.retrieved) == "2026-12-03"

    def test_discovered_scheme_passages_are_dicts(self):
        """DiscoveredScheme passages should be list of dicts."""
        from discovery import DiscoveredScheme
        from datetime import date
        
        scheme = DiscoveredScheme(
            slug="test",
            scheme="Test Scheme",
            state=None,
            level="State",
            score=0.5,
            passages=[
                {"id": "test::0", "text": "text", "section": "Benefits"},
            ],
            sections=["Benefits"],
            url="https://example.test",
            retrieved=date(2026, 1, 1),
        )
        
        assert isinstance(scheme.passages, list)
        assert isinstance(scheme.passages[0], dict)

    def test_discovered_scheme_sections_are_strings(self):
        """DiscoveredScheme sections should be list of strings."""
        from discovery import DiscoveredScheme
        from datetime import date
        
        scheme = DiscoveredScheme(
            slug="test",
            scheme="Test",
            state=None,
            level="Central",
            score=0.9,
            passages=[],
            sections=["Eligibility", "Benefits", "Application"],
            url="https://example.test",
            retrieved=date(2026, 1, 1),
        )
        
        assert all(isinstance(s, str) for s in scheme.sections)


class TestDiscoveryResultDataclass:
    """Tests for DiscoveryResult typed structure."""

    def test_discovery_result_has_required_fields(self):
        """DiscoveryResult must have all required fields."""
        from discovery import DiscoveryResult, DiscoveredScheme
        from datetime import date
        
        result = DiscoveryResult(
            query="scholarships for students",
            schemes=[
                DiscoveredScheme(
                    slug="scheme1",
                    scheme="Scheme 1",
                    state=None,
                    level="Central",
                    score=0.9,
                    passages=[],
                    sections=[],
                    url="https://example.test/1",
                    retrieved=date(2026, 1, 1),
                ),
            ],
            eligible_scheme_count=5,
            scope_source="reviewed_tags",
            truncated=False,
        )
        
        assert result.query == "scholarships for students"
        assert len(result.schemes) == 1
        assert result.eligible_scheme_count == 5
        assert result.scope_source == "reviewed_tags"
        assert result.truncated is False

    def test_scope_source_can_be_global(self):
        """scope_source can be 'global'."""
        from discovery import DiscoveryResult, DiscoveredScheme
        from datetime import date
        
        result = DiscoveryResult(
            query="test",
            schemes=[],
            eligible_scheme_count=0,
            scope_source="global",
            truncated=False,
        )
        
        assert result.scope_source == "global"

    def test_scope_source_can_be_explicit(self):
        """scope_source can be 'explicit'."""
        from discovery import DiscoveryResult
        
        result = DiscoveryResult(
            query="test",
            schemes=[],
            eligible_scheme_count=0,
            scope_source="explicit",
            truncated=False,
        )
        
        assert result.scope_source == "explicit"

    def test_truncated_indicates_context_overflow(self):
        """truncated flag should indicate when context was truncated."""
        from discovery import DiscoveryResult
        
        result = DiscoveryResult(
            query="test",
            schemes=[],
            eligible_scheme_count=0,
            scope_source="reviewed_tags",
            truncated=True,
        )
        
        assert result.truncated is True
