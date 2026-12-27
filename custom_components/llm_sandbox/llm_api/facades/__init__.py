"""Narrow public surface for Monty-facing Home Assistant facades."""

from .context import SafeLLMContext, build_facades, build_llm_context
from .registries import (
    SafeAreaRegistry,
    SafeCategoryRegistry,
    SafeDeviceRegistry,
    SafeEntityRegistry,
    SafeFloorRegistry,
    SafeLabelRegistry,
)
from .services import SafeServiceRegistry
from .state import SafeDate, SafeDateFacade, SafeDateTime, SafeDateTimeFacade, SafeHass, SafeStateMachine

__all__ = (
    "SafeAreaRegistry",
    "SafeCategoryRegistry",
    "SafeDate",
    "SafeDateFacade",
    "SafeDateTime",
    "SafeDateTimeFacade",
    "SafeDeviceRegistry",
    "SafeEntityRegistry",
    "SafeFloorRegistry",
    "SafeHass",
    "SafeLLMContext",
    "SafeLabelRegistry",
    "SafeServiceRegistry",
    "SafeStateMachine",
    "build_facades",
    "build_llm_context",
)
