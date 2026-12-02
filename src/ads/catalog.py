"""Built-in DOOH ad catalog mapped to demographic audience segments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class AdItem:
    ad_id: str
    title: str
    segment: str
    media_url: str
    media_type: str
    tagline: str
    min_audience_age: int | None = None  # age-restricted ad (e.g. alcohol); see AdDecisionEngine


def load_catalog(path: str) -> list[AdItem]:
    """Load an ad catalog from a YAML list of AdItem fields; a default_ambient item is required."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    items = [AdItem(**row) for row in raw]
    if not any(i.segment == "default_ambient" for i in items):
        raise ValueError(f"Ad catalog {path} must contain a 'default_ambient' item")
    return items


def default_ad_catalog() -> list[AdItem]:
    """Return the built-in multi-segment ad playlist."""
    return [
        AdItem(
            ad_id="ad_young_female",
            title="Lumina Glow Skincare & Fashion",
            segment="young_female",
            media_url="/assets/ads/young_female.svg",
            media_type="image/svg+xml",
            tagline="Targeting Young Female Viewers (13-30)",
        ),
        AdItem(
            ad_id="ad_young_male",
            title="Apex Pulse Tech & Activewear",
            segment="young_male",
            media_url="/assets/ads/young_male.svg",
            media_type="image/svg+xml",
            tagline="Targeting Young Male Viewers (13-30)",
        ),
        AdItem(
            ad_id="ad_adult_general",
            title="Urban Roast Coffee & Workspace",
            segment="adult_general",
            media_url="/assets/ads/adult_general.svg",
            media_type="image/svg+xml",
            tagline="Targeting Adult Professionals (31-50)",
        ),
        AdItem(
            ad_id="ad_family_kids",
            title="WonderPark Family & Kids Zone",
            segment="family_kids",
            media_url="/assets/ads/family_kids.svg",
            media_type="image/svg+xml",
            tagline="Targeting Families & Children",
        ),
        AdItem(
            ad_id="ad_senior",
            title="VitalCare Wellness & Pharmacy",
            segment="senior",
            media_url="/assets/ads/senior.svg",
            media_type="image/svg+xml",
            tagline="Targeting Senior Visitors (51+)",
        ),
        AdItem(
            ad_id="ad_default_ambient",
            title="Welcome to Smart Mall — Night Specials",
            segment="default_ambient",
            media_url="/assets/ads/default_ambient.svg",
            media_type="image/svg+xml",
            tagline="Default Ambient Mall Promotion",
        ),
    ]
