"""
Discovery contract and configuration for broad retrieval.

This module provides typed structures for scheme discovery results
and configuration validation for discovery settings.
"""
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Any, Optional
import yaml

from retrieve import load_config


class DiscoveryConfigError(ValueError):
    """Raised when discovery configuration is invalid."""
    pass


# Default discovery configuration values
DEFAULT_DISCOVERY_CONFIG = {
    "enabled": False,
    "candidate_passages": 200,
    "max_schemes": 10,
    "passages_per_scheme": 2,
    "min_schemes": 5,
    "max_context_chars": 8000,
}


def validate_discovery_config(config: Dict[str, Any]) -> bool:
    """
    Validate discovery configuration values.
    
    Args:
        config: Discovery configuration dictionary to validate.
        
    Returns:
        True if validation passes.
        
    Raises:
        DiscoveryConfigError: If any configuration value is invalid.
    """
    # Validate enabled is boolean
    if "enabled" in config:
        if not isinstance(config["enabled"], bool):
            raise DiscoveryConfigError(
                f"discovery.enabled must be a boolean, got {type(config['enabled']).__name__}"
            )
    
    # Validate candidate_passages is positive integer
    if "candidate_passages" in config:
        val = config["candidate_passages"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise DiscoveryConfigError(
                f"discovery.candidate_passages must be a positive integer, got {val!r}"
            )
    
    # Validate max_schemes is at least 1
    if "max_schemes" in config:
        val = config["max_schemes"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise DiscoveryConfigError(
                f"discovery.max_schemes must be >= 1, got {val!r}"
            )
    
    # Validate passages_per_scheme is at least 1
    if "passages_per_scheme" in config:
        val = config["passages_per_scheme"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise DiscoveryConfigError(
                f"discovery.passages_per_scheme must be >= 1, got {val!r}"
            )
    
    # Validate min_schemes is non-negative
    if "min_schemes" in config:
        val = config["min_schemes"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise DiscoveryConfigError(
                f"discovery.min_schemes must be >= 0, got {val!r}"
            )
    
    # Validate min_schemes <= max_schemes
    min_schemes = config.get("min_schemes", DEFAULT_DISCOVERY_CONFIG["min_schemes"])
    max_schemes = config.get("max_schemes", DEFAULT_DISCOVERY_CONFIG["max_schemes"])
    if min_schemes > max_schemes:
        raise DiscoveryConfigError(
            f"discovery.min_schemes ({min_schemes}) cannot exceed "
            f"discovery.max_schemes ({max_schemes})"
        )
    
    # Validate max_context_chars is positive integer
    if "max_context_chars" in config:
        val = config["max_context_chars"]
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise DiscoveryConfigError(
                f"discovery.max_context_chars must be a positive integer, got {val!r}"
            )
    
    return True


def get_discovery_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Get discovery configuration with defaults applied.
    
    Args:
        config_path: Path to config.yaml file.
        
    Returns:
        Discovery configuration dictionary with all values populated.
    """
    config = load_config(config_path)
    retrieval_config = config.get("retrieval", {})
    discovery_override = retrieval_config.get("discovery", {})
    
    # Merge defaults with overrides
    result = dict(DEFAULT_DISCOVERY_CONFIG)
    result.update(discovery_override)
    
    # Validate the merged configuration
    validate_discovery_config(result)
    
    return result


@dataclass
class DiscoveredScheme:
    """
    A scheme discovered through broad retrieval.
    
    Attributes:
        slug: URL-friendly identifier for the scheme.
        scheme: Human-readable scheme name.
        state: State name for state schemes, None for central schemes.
        level: 'Central' or 'State' level.
        score: Relevance score from retrieval.
        passages: List of passage dicts (with text, section, etc.).
        sections: List of section names covered by this scheme.
        url: URL to the scheme information.
        retrieved: Date when scheme data was retrieved.
    """
    slug: str
    scheme: str
    state: Optional[str]
    level: str
    score: float
    passages: List[Dict[str, Any]]
    sections: List[str]
    url: str
    retrieved: date


@dataclass
class DiscoveryResult:
    """
    Result of a broad discovery query.
    
    Attributes:
        query: The original user query.
        schemes: List of discovered schemes.
        eligible_scheme_count: Total number of eligible schemes found.
        scope_source: Source of the scope - 'reviewed_tags', 'global', or 'explicit'.
        truncated: Whether the context was truncated due to max_context_chars.
    """
    query: str
    schemes: List[DiscoveredScheme]
    eligible_scheme_count: int
    scope_source: str
    truncated: bool
