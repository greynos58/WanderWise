"""
WanderWise – Your AI Travel Planner
A modern travel-tech web application powered by Streamlit and Google's Gemini API
using the official google-genai Python SDK.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import httpx
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

# Load local environment variables from .env (if present)
load_dotenv()

# Constants for UI choices and defaults
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
TRAVEL_STYLES = ("Budget", "Moderate", "Luxury")
BUDGET_PREFERENCES = {
    "Budget Saver": (
        "Economical tier: recommend budget hostels, guesthouses, or standard 2-star stays, "
        "local eateries/street food, sleeper/rail/shared transit, and free or low-cost attractions."
    ),
    "Balanced Experience": (
        "Mid-range comfort tier: recommend solid 3-star hotels or well-rated homestays, "
        "sit-down regional restaurants, comfortable AC rail/cab or standard economy intercity transit, "
        "and worthwhile paid sightseeing experiences."
    ),
    "Premium / Use My Budget": (
        "Upscale experience tier: recommend upscale 4-to-5-star hotels or boutique resorts, "
        "fine dining, flights or private AC chauffeur vehicles, and curated or private guided "
        "experiences at realistic upper-tier market rates (without inventing absurd filler costs)."
    ),
}
DEFAULT_BUDGET_PREFERENCE = "Balanced Experience"
INTEREST_OPTIONS = (
    "Sightseeing",
    "Adventure",
    "Nature",
    "Food",
    "Shopping",
    "History",
    "Relaxation",
)
MIN_DAYS = 1
MAX_DAYS = 15

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

FEATURED_DESTINATIONS = (
    {
        "name": "Bali",
        "region": "Indonesia",
        "tagline": "Emerald rice terraces, sacred temples, and serene coastal sunsets.",
        "image": "dest_bali.jpg",
        "fallback_gradient": "linear-gradient(135deg, #1E4D3B 0%, #2F7A5E 55%, #D99B52 100%)",
    },
    {
        "name": "Switzerland",
        "region": "Europe",
        "tagline": "Turquoise alpine lakes, scenic rail journeys, and snow-dusted peaks.",
        "image": "dest_switzerland.jpg",
        "fallback_gradient": "linear-gradient(135deg, #173B4D 0%, #2D6A7E 55%, #A7C7D9 100%)",
    },
    {
        "name": "Goa",
        "region": "India",
        "tagline": "Palm-fringed golden beaches, heritage quarters, and vibrant coastal cuisine.",
        "image": "dest_goa.jpg",
        "fallback_gradient": "linear-gradient(135deg, #1D4E56 0%, #3E8E7E 50%, #E88B5A 100%)",
    },
    {
        "name": "Paris",
        "region": "France",
        "tagline": "Sunlit boulevards, iconic art museums, and timeless corner cafés.",
        "image": "dest_paris.jpg",
        "fallback_gradient": "linear-gradient(135deg, #273248 0%, #5B5368 55%, #D89A6C 100%)",
    },
)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class TravelPlannerError(Exception):
    """User-friendly error raised when configuration or AI generation fails."""


# ---------------------------------------------------------------------------
# Structured Output Schema (Pydantic Models)
# ---------------------------------------------------------------------------
class DayPlan(BaseModel):
    """Represents a single day's travel schedule."""

    day_number: int = Field(..., ge=1, description="Sequential day number starting at 1.")
    title: str = Field(..., min_length=1, description="Short theme or title for the day.")
    morning: str = Field(..., min_length=1, description="Morning plan and activities.")
    afternoon: str = Field(..., min_length=1, description="Afternoon plan and activities.")
    evening: str = Field(..., min_length=1, description="Evening plan and activities.")
    recommended_attractions: list[str] = Field(
        default_factory=list,
        description="Key attractions and experiences recommended for this day.",
    )
    suggested_local_food: list[str] = Field(
        default_factory=list,
        description="Local dishes or food experiences to try on this day.",
    )
    estimated_day_cost_inr: int = Field(
        ...,
        ge=0,
        description="AI-estimated total expense for this day in INR for the whole group.",
    )


class BudgetBreakdown(BaseModel):
    """Represents independently estimated trip expenses in INR across all six categories."""

    intercity_transportation_inr: int = Field(
        default=0,
        ge=0,
        description="Estimated round-trip intercity travel cost in INR between departure city and destination for the group.",
    )
    accommodation_inr: int = Field(..., ge=0, description="Estimated stay cost in INR.")
    food_inr: int = Field(..., ge=0, description="Estimated food and dining cost in INR.")
    local_transportation_inr: int = Field(
        ..., ge=0, description="Estimated local sightseeing transport cost in INR."
    )
    activities_sightseeing_inr: int = Field(
        ..., ge=0, description="Estimated entry fees and activities cost in INR."
    )
    miscellaneous_inr: int = Field(
        ..., ge=0, description="Estimated miscellaneous expenses in INR."
    )

    @property
    def total_inr(self) -> int:
        """Compute exact total estimated cost across all six categories."""
        return (
            self.intercity_transportation_inr
            + self.accommodation_inr
            + self.food_inr
            + self.local_transportation_inr
            + self.activities_sightseeing_inr
            + self.miscellaneous_inr
        )


class CostEstimate(BaseModel):
    """
    Stage A: Independent trip cost estimate in INR.
    Generated strictly from trip parameters, style, and budget mode — never conditioned on user budget.
    """

    intercity_transportation_inr: int = Field(
        ...,
        ge=0,
        description="Estimated round-trip intercity travel cost in INR for the entire group.",
    )
    accommodation_inr: int = Field(
        ...,
        ge=0,
        description="Estimated accommodation cost in INR for all nights and rooms needed by the group.",
    )
    food_inr: int = Field(
        ...,
        ge=0,
        description="Estimated food and dining cost in INR for the entire group across all days.",
    )
    local_transportation_inr: int = Field(
        ...,
        ge=0,
        description="Estimated local sightseeing and in-city transport cost in INR for the entire group.",
    )
    activities_sightseeing_inr: int = Field(
        ...,
        ge=0,
        description="Estimated entry fees, permits, and activities cost in INR for the entire group.",
    )
    miscellaneous_inr: int = Field(
        ...,
        ge=0,
        description="Estimated incidental/miscellaneous buffer in INR for the entire group.",
    )
    rooms_assumed: int = Field(
        default=1,
        ge=1,
        description="Number of rooms or stay units assumed for the group size.",
    )
    nights_assumed: int = Field(
        default=1,
        ge=0,
        description="Number of accommodation nights assumed.",
    )
    intercity_mode_assumed: str = Field(
        default="",
        description="Assumed round-trip intercity transport mode matching travel style and budget mode.",
    )
    accommodation_tier_assumed: str = Field(
        default="",
        description="Assumed accommodation category matching travel style and budget mode.",
    )
    cost_assumptions: list[str] = Field(
        default_factory=list,
        description="Concise bullet points showing realistic unit rates and group assumptions.",
    )

    def to_breakdown(self) -> BudgetBreakdown:
        """Convert this independent Stage A estimate into a BudgetBreakdown model."""
        return BudgetBreakdown(
            intercity_transportation_inr=self.intercity_transportation_inr,
            accommodation_inr=self.accommodation_inr,
            food_inr=self.food_inr,
            local_transportation_inr=self.local_transportation_inr,
            activities_sightseeing_inr=self.activities_sightseeing_inr,
            miscellaneous_inr=self.miscellaneous_inr,
        )


class ItineraryNarrative(BaseModel):
    """
    Stage B: Day-by-day schedule and guidance anchored to Stage A costs and Stage B feasibility.
    """

    destination_intro: str = Field(
        ..., min_length=1, description="Short welcoming overview of the destination."
    )
    infeasibility_reasons: list[str] = Field(
        default_factory=list,
        description="Specific Stage A cost drivers exceeding the user's entered budget, if insufficient.",
    )
    recommended_adjustments: list[str] = Field(
        default_factory=list,
        description="Practical alternatives (revised budget, Budget Saver mode, or shorter trip) if insufficient.",
    )
    unused_budget_explanation: str = Field(
        default="",
        description="Explanation when remaining budget far exceeds realistic trip costs.",
    )
    days: list[DayPlan] = Field(
        default_factory=list,
        description="Day-by-day travel schedule (empty if budget is insufficient).",
    )
    budget_assessment: str = Field(
        default="",
        description="Explanation comparing the fixed Stage A estimate against the user's entered budget.",
    )
    accommodation_suggestions: list[str] = Field(
        default_factory=list,
        description="Suggested neighbourhoods, hotel tiers, or property styles (without fake live prices).",
    )
    transportation_recommendations: list[str] = Field(
        default_factory=list,
        description="Practical guidance on reaching the destination and travelling locally.",
    )
    practical_tips: list[str] = Field(
        default_factory=list,
        description="Practical travel tips tailored to the destination and trip.",
    )
    packing_checklist: list[str] = Field(
        default_factory=list,
        description="Smart packing checklist tailored to destination, duration, and planned activities.",
    )


class TravelItinerary(BaseModel):
    """Complete travel itinerary and deterministic budget feasibility result."""

    destination_intro: str = Field(
        ..., min_length=1, description="Short welcoming overview of the destination."
    )
    budget_feasibility: Literal["insufficient", "sufficient", "generous"] = Field(
        default="sufficient",
        description=(
            "Deterministic Stage B classification: 'insufficient', 'sufficient', or 'generous'."
        ),
    )
    estimated_minimum_budget_inr: int = Field(
        default=0,
        ge=0,
        description="Independent Stage A estimated total trip cost in INR for the selected style and mode.",
    )
    cost_assumptions: list[str] = Field(
        default_factory=list,
        description="Unit assumptions underlying Stage A independent cost estimation.",
    )
    infeasibility_reasons: list[str] = Field(
        default_factory=list,
        description="Specific cost drivers making the entered budget infeasible, if insufficient.",
    )
    recommended_adjustments: list[str] = Field(
        default_factory=list,
        description="Suggested revised budget, shorter duration, or practical adjustments if insufficient.",
    )
    unused_budget_explanation: str = Field(
        default="",
        description="Explanation when remaining budget exceeds realistic trip costs.",
    )
    days: list[DayPlan] = Field(
        default_factory=list,
        description="Day-by-day travel schedule (empty if budget is insufficient).",
    )
    budget_breakdown: BudgetBreakdown
    budget_assessment: str = Field(
        default="",
        description=(
            "Explanation of how the independent cost estimate compares with the user's entered budget."
        ),
    )
    accommodation_suggestions: list[str] = Field(
        default_factory=list,
        description="Suggested neighbourhoods, hotel tiers, or property styles (without fake live prices).",
    )
    transportation_recommendations: list[str] = Field(
        default_factory=list,
        description="Practical guidance on reaching the destination and travelling locally.",
    )
    practical_tips: list[str] = Field(
        default_factory=list,
        description="Practical travel tips tailored to the destination and trip.",
    )
    packing_checklist: list[str] = Field(
        default_factory=list,
        description="Smart packing checklist tailored to destination, duration, and planned activities.",
    )


class AssistantReply(BaseModel):
    """Structured response from the AI Travel Assistant for Q&A or day modifications."""

    answer: str = Field(
        ...,
        min_length=1,
        description="Helpful response answering the user's question or explaining proposed itinerary changes.",
    )
    has_itinerary_modification: bool = Field(
        default=False,
        description="True only when the user requested modifying an existing itinerary day.",
    )
    modification_summary: str = Field(
        default="",
        description="Concise summary of the proposed change to the day and/or budget.",
    )
    updated_day: DayPlan | None = Field(
        default=None,
        description="Complete updated DayPlan matching the target day_number when modifying a day.",
    )
    updated_budget_breakdown: BudgetBreakdown | None = Field(
        default=None,
        description="Updated 5-category trip budget breakdown in INR if the modification changes trip expenses.",
    )


# ---------------------------------------------------------------------------
# Configuration & Validation Helpers
# ---------------------------------------------------------------------------
def get_config_value(key: str, default: str | None = None) -> str | None:
    """
    Read a configuration value safely from environment variables first,
    then from Streamlit Cloud secrets (st.secrets) if available.
    """
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()

    try:
        secret_val = st.secrets.get(key)
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; ignore safely.
        pass

    return default


def get_api_key() -> str:
    """Retrieve and validate the presence of GEMINI_API_KEY without exposing it."""
    api_key = get_config_value("GEMINI_API_KEY")
    placeholders = {"your_gemini_api_key_here", "your-api-key", "replace_me"}
    if not api_key or api_key.lower() in placeholders:
        raise TravelPlannerError(
            "Gemini API key is missing. Please add `GEMINI_API_KEY` to your local "
            "`.env` file or configure it in Streamlit Cloud Secrets."
        )
    return api_key


def get_model_name() -> str:
    """Return the configured Gemini model name, defaulting to gemini-3.5-flash-lite."""
    return get_config_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL


def _validate_city_text(value: str, field_label: str, example: str) -> tuple[str, str | None]:
    """Normalize and validate a city/destination name."""
    cleaned = " ".join(value.split())
    if not cleaned:
        return "", f"Please enter a {field_label} (for example: {example})."
    if len(cleaned) < 2:
        return "", f"{field_label.capitalize()} must be at least 2 characters long."
    if not re.search(r"[A-Za-z]", cleaned):
        return "", f"Please enter a valid {field_label} containing letters."
    return cleaned, None


def validate_inputs(
    departure_city: str,
    destination: str,
    departure_date: date | None,
    return_date: date | None,
    days: int,
    travellers: int,
    budget_inr: int,
    travel_style: str,
    budget_preference: str,
    interests: list[str],
    preferences: str = "",
) -> tuple[dict[str, Any] | None, list[str]]:
    """
    Validate all user inputs before calling the Gemini API.
    Returns (cleaned_inputs, error_messages).
    """
    errors_list: list[str] = []

    clean_departure, dep_err = _validate_city_text(
        departure_city, "departure city", "Delhi, Mumbai, or Bengaluru"
    )
    if dep_err:
        errors_list.append(dep_err)

    clean_destination, dest_err = _validate_city_text(
        destination, "destination", "Jaipur, Goa, or Bali"
    )
    if dest_err:
        errors_list.append(dest_err)

    if not isinstance(departure_date, date) or not isinstance(return_date, date):
        errors_list.append("Please select both a departure date and a return date.")
    elif return_date <= departure_date:
        errors_list.append("Return date must be after the departure date.")

    if not isinstance(days, int) or days < MIN_DAYS or days > MAX_DAYS:
        errors_list.append(f"Number of days must be between {MIN_DAYS} and {MAX_DAYS}.")

    if not isinstance(travellers, int) or travellers < 1:
        errors_list.append("Number of travellers must be at least 1.")

    if not isinstance(budget_inr, (int, float)) or budget_inr <= 0:
        errors_list.append("Total budget (in INR) must be greater than 0.")

    if travel_style not in TRAVEL_STYLES:
        errors_list.append(
            f"Please choose a valid travel style: {', '.join(TRAVEL_STYLES)}."
        )

    if budget_preference not in BUDGET_PREFERENCES:
        errors_list.append(
            f"Please choose a valid budget preference: {', '.join(BUDGET_PREFERENCES.keys())}."
        )

    clean_interests = [item for item in interests if item in INTEREST_OPTIONS]
    if not clean_interests:
        errors_list.append("Please select at least one travel interest.")

    clean_preferences = preferences.strip()
    if len(clean_preferences) > 500:
        errors_list.append("Additional preferences must be 500 characters or fewer.")

    if errors_list:
        return None, errors_list

    assert isinstance(departure_date, date) and isinstance(return_date, date)
    date_nights = (return_date - departure_date).days
    date_days_inclusive = date_nights + 1
    nights = (
        date_nights
        if int(days) in (date_nights, date_days_inclusive)
        else max(0, int(days) - 1)
    )

    date_mismatch_note = ""
    if int(days) not in (date_nights, date_days_inclusive):
        date_mismatch_note = (
            f"Your selected travel dates ({departure_date.strftime('%d %b %Y')} to "
            f"{return_date.strftime('%d %b %Y')}) span {date_nights} night(s) "
            f"({date_days_inclusive} calendar days), while your chosen trip duration is "
            f"{int(days)} day(s). Your itinerary schedules {int(days)} day(s) within that window."
        )

    cleaned = {
        "departure_city": clean_departure,
        "destination": clean_destination,
        "departure_date": departure_date.isoformat(),
        "return_date": return_date.isoformat(),
        "days": int(days),
        "nights": int(nights),
        "date_span_nights": date_nights,
        "date_mismatch_note": date_mismatch_note,
        "travellers": int(travellers),
        "budget_inr": int(budget_inr),
        "travel_style": travel_style,
        "budget_preference": budget_preference,
        "interests": clean_interests,
        "preferences": clean_preferences,
    }
    return cleaned, []


# ---------------------------------------------------------------------------
# External Booking Search Links (URL-Encoded Search Shortcuts)
# ---------------------------------------------------------------------------
def build_booking_links(
    trip_inputs: dict[str, Any],
    attractions: list[str] | None = None,
) -> dict[str, Any]:
    """
    Construct safe, URL-encoded search shortcuts for external travel websites.
    Never fabricates booking confirmations or scrapes live prices.
    """
    departure_city = trip_inputs["departure_city"]
    destination = trip_inputs["destination"]
    dep_date = trip_inputs["departure_date"]
    ret_date = trip_inputs["return_date"]
    travellers = int(trip_inputs["travellers"])

    flight_query = (
        f"Flights from {departure_city} to {destination} "
        f"on {dep_date} returning {ret_date}"
    )
    flights_url = "https://www.google.com/travel/flights?" + urlencode({"q": flight_query})

    hotels_url = "https://www.booking.com/searchresults.html?" + urlencode(
        {
            "ss": destination,
            "checkin": dep_date,
            "checkout": ret_date,
            "group_adults": travellers,
        }
    )

    activities_url = "https://www.getyourguide.com/s/?" + urlencode(
        {"q": f"{destination} tours and activities"}
    )

    maps_url = "https://www.google.com/maps/search/?" + urlencode(
        {"api": "1", "query": destination}
    )

    attraction_links: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in attractions or []:
        clean_name = " ".join(str(name).split())
        key = clean_name.lower()
        if clean_name and key not in seen:
            seen.add(key)
            url = "https://www.google.com/maps/search/?" + urlencode(
                {"api": "1", "query": f"{clean_name}, {destination}"}
            )
            attraction_links.append((clean_name, url))
        if len(attraction_links) >= 10:
            break

    return {
        "flights_url": flights_url,
        "hotels_url": hotels_url,
        "activities_url": activities_url,
        "maps_url": maps_url,
        "attraction_links": attraction_links,
    }


# ---------------------------------------------------------------------------
# Prompt Builder & Gemini API Integration
# ---------------------------------------------------------------------------
# Stage A (Independent Cost Estimation) & Stage B (Deterministic Feasibility)
# ---------------------------------------------------------------------------
def get_estimation_signature(trip_inputs: dict[str, Any]) -> tuple[Any, ...]:
    """
    Build a canonical cache key containing ONLY budget-independent trip inputs.
    Changing `budget_inr` never alters this signature.
    """
    days = int(trip_inputs["days"])
    nights = int(trip_inputs.get("nights", max(0, days - 1)))
    return (
        str(trip_inputs["departure_city"]).strip().lower(),
        str(trip_inputs["destination"]).strip().lower(),
        str(trip_inputs["departure_date"]),
        str(trip_inputs["return_date"]),
        days,
        nights,
        int(trip_inputs["travellers"]),
        str(trip_inputs["travel_style"]),
        str(trip_inputs["budget_preference"]),
        tuple(sorted(str(item) for item in trip_inputs.get("interests", []))),
        str(trip_inputs.get("preferences", "")).strip().lower(),
    )


def evaluate_budget_breakdown(
    breakdown: BudgetBreakdown, trip_inputs: dict[str, Any]
) -> dict[str, Any]:
    """
    Stage B deterministic financial arithmetic and feasibility evaluation.
    Computes exact totals, per-person cost, shortfall, and remaining surplus.
    """
    categories = (
        breakdown.intercity_transportation_inr,
        breakdown.accommodation_inr,
        breakdown.food_inr,
        breakdown.local_transportation_inr,
        breakdown.activities_sightseeing_inr,
        breakdown.miscellaneous_inr,
    )
    if any(amount < 0 for amount in categories):
        raise TravelPlannerError(
            "Received negative expense values from Gemini. Please click 'Generate Again' to retry."
        )

    estimated_total = sum(categories)
    user_budget = int(trip_inputs["budget_inr"])
    travellers = max(1, int(trip_inputs["travellers"]))
    budget_shortfall = max(0, estimated_total - user_budget)
    remaining_budget = max(0, user_budget - estimated_total)
    per_person_estimated = round(estimated_total / travellers)
    per_person_budget = round(user_budget / travellers)

    if user_budget < estimated_total:
        feasibility: Literal["insufficient", "sufficient", "generous"] = "insufficient"
    elif (
        estimated_total > 0
        and user_budget >= int(estimated_total * 1.4)
        and remaining_budget >= 15000
    ):
        feasibility = "generous"
    else:
        feasibility = "sufficient"

    return {
        "user_budget_inr": user_budget,
        "estimated_total_inr": estimated_total,
        "budget_shortfall_inr": budget_shortfall,
        "remaining_budget_inr": remaining_budget,
        "per_person_estimated_inr": per_person_estimated,
        "per_person_budget_inr": per_person_budget,
        "travellers": travellers,
        "feasibility": feasibility,
    }


def compute_budget_summary(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> dict[str, Any]:
    """
    Validate all six category-wise costs and return exact deterministic financial metrics.
    """
    return evaluate_budget_breakdown(itinerary.budget_breakdown, trip_inputs)


def build_cost_estimation_prompt(trip_inputs: dict[str, Any]) -> str:
    """
    Stage A prompt: estimate realistic INR group trip costs strictly from route, dates,
    duration, nights, group size, style, budget mode, and interests.
    NEVER receives or mentions the user's entered budget (`budget_inr`).
    """
    days = int(trip_inputs["days"])
    nights = int(trip_inputs.get("nights", max(0, days - 1)))
    travellers = int(trip_inputs["travellers"])
    interests_text = ", ".join(trip_inputs["interests"])
    preferences_text = (
        trip_inputs["preferences"]
        if trip_inputs.get("preferences")
        else "No extra preferences specified."
    )
    budget_pref = trip_inputs["budget_preference"]
    budget_guidance = BUDGET_PREFERENCES[budget_pref]

    return f"""
Estimate the realistic, independent market cost in INR (Indian Rupees) in JSON format for the following group trip:

- Departure city: {trip_inputs['departure_city']}
- Destination: {trip_inputs['destination']}
- Travel dates: {trip_inputs['departure_date']} to {trip_inputs['return_date']}
- Trip duration: {days} day(s)
- Accommodation nights: {nights} night(s)
- Number of travellers: {travellers}
- Travel style: {trip_inputs['travel_style']}
- Selected experience tier (Budget Mode): {budget_pref}
  Tier definition: {budget_guidance}
- Interests: {interests_text}
- Additional preferences: {preferences_text}

STRICT INDEPENDENT ESTIMATION RULES (STAGE A):
1. Estimate realistic real-world ground costs in INR for ALL {travellers} traveller(s) combined across ALL 6 expense categories:
   - `intercity_transportation_inr`: Round-trip travel between {trip_inputs['departure_city']} and {trip_inputs['destination']} for {travellers} people (matching {trip_inputs['travel_style']} + {budget_pref} mode; e.g., AC rail/bus/cab/flights depending on distance and mode).
   - `accommodation_inr`: {nights} night(s) of stay for {travellers} people in {trip_inputs['destination']} (`rooms_assumed` should reflect realistic occupancy, typically 2–3 guests per room for groups, or group dorms/hostels for Budget Saver).
   - `food_inr`: All {days} day(s) of meals, breakfast/lunch/dinner, snacks, and tea/coffee for {travellers} travellers.
   - `local_transportation_inr`: Local sightseeing cabs/tempo traveller/auto/public transit for {travellers} travellers over {days} day(s) (remember larger groups such as 6–12 travellers require a tempo traveller or multiple SUVs).
   - `activities_sightseeing_inr`: Entry tickets, cable cars/permits, adventure or cultural experiences for {travellers} people aligned with: {interests_text}.
   - `miscellaneous_inr`: Realistic 5–10% practical buffer (tolls, parking, local permits, tips, drinking water).
2. Anchor strictly to real-world Indian/international travel market rates for the chosen tier (`{budget_pref}` and `{trip_inputs['travel_style']}`):
   - "Budget Saver" < "Balanced Experience" < "Premium / Use My Budget" in unit quality.
   - Never fabricate impossibly low prices (such as ₹100/night private rooms or ₹50/day full meals).
   - Never add absurd filler luxury items (private jets, yachts, fake fees).
3. Record your exact assumptions cleanly in `rooms_assumed`, `nights_assumed` ({nights}), `intercity_mode_assumed`, `accommodation_tier_assumed`, and 3–5 concise unit-rate items in `cost_assumptions`.
""".strip()


def build_travel_prompt(trip_inputs: dict[str, Any]) -> str:
    """Backward-compatible wrapper returning Stage A's budget-independent cost prompt."""
    return build_cost_estimation_prompt(trip_inputs)


def build_itinerary_prompt(
    trip_inputs: dict[str, Any],
    cost_estimate: CostEstimate,
    feasibility_summary: dict[str, Any],
) -> str:
    """
    Stage B prompt: build either shortfall guidance (`insufficient`) or a full day-by-day
    itinerary (`sufficient`/`generous`) strictly locked to Stage A's independent cost estimate.
    """
    breakdown = cost_estimate.to_breakdown()
    est_total = feasibility_summary["estimated_total_inr"]
    user_budget = feasibility_summary["user_budget_inr"]
    shortfall = feasibility_summary["budget_shortfall_inr"]
    remaining = feasibility_summary["remaining_budget_inr"]
    feasibility = feasibility_summary["feasibility"]
    days = int(trip_inputs["days"])
    nights = int(trip_inputs.get("nights", max(0, days - 1)))
    travellers = int(trip_inputs["travellers"])
    on_trip_total = est_total - breakdown.intercity_transportation_inr
    approx_daily = round(on_trip_total / max(1, days))
    assumptions_text = "\n".join(f"  * {item}" for item in cost_estimate.cost_assumptions) or "  * Standard tier assumptions."

    if feasibility == "insufficient":
        mode_instructions = f"""
STAGE B STATUS: INSUFFICIENT BUDGET (DETERMINISTIC PYTHON RESULT)
- The user's entered budget (₹{user_budget:,}) is BELOW Stage A's fixed estimated cost (₹{est_total:,}).
- Shortfall is EXACTLY ₹{shortfall:,}.
- You MUST:
  1. Set `days` to `[]` (do NOT fabricate a fake full itinerary).
  2. Populate `infeasibility_reasons` using the exact Stage A numbers above (highlighting major cost drivers such as intercity travel, accommodation rooms/nights, local transport, and meals).
  3. Populate `recommended_adjustments` with concrete, practical ways to bridge the ₹{shortfall:,} gap (for example: increase budget to at least ₹{est_total:,}, try "Budget Saver" mode, switch intercity transport to sleeper/AC train, or shorten trip duration).
  4. Write a concise `budget_assessment` explaining the ₹{shortfall:,} shortfall accurately using ONLY Stage A's ₹{est_total:,} estimate.
  5. Do NOT quote or invent a higher minimum cost than ₹{est_total:,}. Set `unused_budget_explanation` to `""`.
""".strip()
    elif feasibility == "generous":
        mode_instructions = f"""
STAGE B STATUS: GENEROUS SURPLUS (DETERMINISTIC PYTHON RESULT)
- The user's entered budget (₹{user_budget:,}) exceeds Stage A's fixed estimated cost (₹{est_total:,}) by ₹{remaining:,}.
- You MUST:
  1. Generate ALL {days} day plan(s) numbered 1 to {days} matching `{trip_inputs['budget_preference']}` tier.
  2. Keep each day's `estimated_day_cost_inr` realistic and aligned with the Stage A on-trip share (~₹{approx_daily:,}/day on average; never inflate expenses to match ₹{user_budget:,}!).
  3. Populate `unused_budget_explanation` and `budget_assessment` clearly explaining that Stage A's estimated trip cost is ₹{est_total:,}, leaving ₹{remaining:,} as unspent buffer/savings (without inventing absurd filler expenses or claiming more budget is needed).
  4. Leave `infeasibility_reasons` empty (`[]`).
""".strip()
    else:
        mode_instructions = f"""
STAGE B STATUS: SUFFICIENT BUDGET (DETERMINISTIC PYTHON RESULT)
- The user's entered budget (₹{user_budget:,}) covers Stage A's fixed estimated cost (₹{est_total:,}), leaving ₹{remaining:,} remaining buffer.
- You MUST:
  1. Generate ALL {days} day plan(s) numbered 1 to {days} matching `{trip_inputs['budget_preference']}` tier.
  2. Keep each day's `estimated_day_cost_inr` consistent with the Stage A on-trip share (~₹{approx_daily:,}/day on average; never claim the trip needs more than ₹{user_budget:,}!).
  3. Write a concise `budget_assessment` noting that ₹{user_budget:,} covers the ₹{est_total:,} estimated cost with ₹{remaining:,} remaining contingency.
  4. Leave `infeasibility_reasons` empty (`[]`) and `unused_budget_explanation` empty (`""`).
""".strip()

    interests_text = ", ".join(trip_inputs["interests"])
    preferences_text = trip_inputs.get("preferences") or "No extra preferences specified."

    return f"""
Create the travel itinerary narrative and practical recommendations in JSON format anchored STRICTLY to the already-calculated Stage A trip cost below.

TRIP CONTEXT:
- Route: {trip_inputs['departure_city']} -> {trip_inputs['destination']}
- Dates: {trip_inputs['departure_date']} to {trip_inputs['return_date']} ({days} day(s), {nights} night(s))
- Travellers: {travellers}
- Travel style & mode: {trip_inputs['travel_style']} | {trip_inputs['budget_preference']}
- Interests: {interests_text}
- Additional preferences: {preferences_text}

FIXED STAGE A INDEPENDENT COST ESTIMATE (DO NOT ALTER OR INFLATE):
- Intercity Transportation ({cost_estimate.intercity_mode_assumed or 'round-trip'}): ₹{breakdown.intercity_transportation_inr:,}
- Accommodation ({cost_estimate.rooms_assumed} room(s) x {cost_estimate.nights_assumed} night(s), {cost_estimate.accommodation_tier_assumed or trip_inputs['budget_preference']}): ₹{breakdown.accommodation_inr:,}
- Food & Dining: ₹{breakdown.food_inr:,}
- Local Transportation: ₹{breakdown.local_transportation_inr:,}
- Activities & Sightseeing: ₹{breakdown.activities_sightseeing_inr:,}
- Miscellaneous Expenses: ₹{breakdown.miscellaneous_inr:,}
- FIXED Estimated Total (Group): ₹{est_total:,} (approx. ₹{feasibility_summary['per_person_estimated_inr']:,} per person)
- Stage A Assumptions:
{assumptions_text}

STAGE B FINANCIAL COMPARISON:
- User Entered Budget: ₹{user_budget:,}
- Budget Shortfall: ₹{shortfall:,}
- Remaining Budget: ₹{remaining:,}

{mode_instructions}

ADDITIONAL REQUIRED FIELDS:
- `destination_intro`: Engaging overview of {trip_inputs['destination']}.
- `accommodation_suggestions`: 3–5 neighbourhood/property-tier suggestions matching `{trip_inputs['budget_preference']}` (NO fake live prices).
- `transportation_recommendations`: Reaching {trip_inputs['destination']} from {trip_inputs['departure_city']} and local group mobility for {travellers} people.
- `practical_tips`: 4–6 practical tips (etiquette, packing, transit, advance booking).
- `packing_checklist`: 8–14 smart items tailored to {trip_inputs['destination']}, {days} day(s), and selected interests.
- NEVER invent live hotel rates, live flight fares, real-time availability, or live weather forecasts.
""".strip()


def _extract_json_payload(raw_text: str) -> str:
    """Strip optional markdown code fences if the model wraps JSON in ```json ... ```."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_model_response(
    response: Any, model_cls: type[BaseModel], label: str
) -> BaseModel:
    """Shared strict parser for SDK-parsed or raw JSON Gemini responses."""
    if response is None:
        raise TravelPlannerError(f"Received an empty {label} response from Gemini. Please try again.")

    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, model_cls):
        return parsed_obj
    if isinstance(parsed_obj, dict):
        try:
            return model_cls.model_validate(parsed_obj)
        except ValidationError as exc:
            raise TravelPlannerError(
                f"Gemini returned an incomplete {label} structure. Please try again."
            ) from exc

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise TravelPlannerError(
            f"Gemini did not return any {label} text. Please try again."
        )

    try:
        data = json.loads(_extract_json_payload(str(raw_text)))
        return model_cls.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise TravelPlannerError(
            f"Could not read the {label} format returned by Gemini. Please click "
            "'Generate Again' to retry."
        ) from exc


def parse_cost_estimate_response(response: Any) -> CostEstimate:
    """Validate and convert a Gemini SDK response into CostEstimate."""
    parsed = _parse_model_response(response, CostEstimate, "cost estimate")
    assert isinstance(parsed, CostEstimate)
    return parsed


def parse_narrative_response(response: Any) -> ItineraryNarrative:
    """Validate and convert a Gemini SDK response into ItineraryNarrative."""
    parsed = _parse_model_response(response, ItineraryNarrative, "itinerary")
    assert isinstance(parsed, ItineraryNarrative)
    return parsed


def parse_itinerary_response(response: Any) -> TravelItinerary:
    """
    Validate and convert a Gemini SDK response (or mock response) into TravelItinerary.
    Raises TravelPlannerError if the response is empty or invalid.
    """
    parsed = _parse_model_response(response, TravelItinerary, "itinerary")
    assert isinstance(parsed, TravelItinerary)
    return parsed


def validate_itinerary_output(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> TravelItinerary:
    """
    Enforce Stage B deterministic consistency on any TravelItinerary object:
    total, per-person, shortfall, remaining, and feasibility status always match exact category sums.
    """
    summary = compute_budget_summary(itinerary, trip_inputs)
    feasibility = summary["feasibility"]
    itinerary.budget_feasibility = feasibility
    itinerary.estimated_minimum_budget_inr = int(summary["estimated_total_inr"])
    if feasibility == "insufficient":
        itinerary.unused_budget_explanation = ""
    else:
        itinerary.infeasibility_reasons = []
        if feasibility == "sufficient":
            itinerary.unused_budget_explanation = ""
    return itinerary


def _call_gemini_json(
    prompt: str,
    system_instruction: str,
    response_schema: type[BaseModel],
    temperature: float = 0.7,
    client: Any | None = None,
    model_name: str | None = None,
) -> Any:
    """Shared Gemini SDK call helper with unified API, quota, and network error handling."""
    if client is None:
        api_key = get_api_key()
        client = genai.Client(api_key=api_key)

    selected_model = model_name or get_model_name()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=response_schema,
    )

    try:
        return client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=config,
        )
    except errors.APIError as exc:
        status_code = getattr(exc, "code", None)
        error_msg = str(exc).lower()

        if status_code in (401, 403) or "api key" in error_msg or "permission" in error_msg:
            raise TravelPlannerError(
                "Authentication failed with the Gemini API. Please check that your "
                "`GEMINI_API_KEY` is valid and has Gemini API access enabled."
            ) from exc
        if status_code == 429 or "quota" in error_msg or "resource_exhausted" in error_msg:
            raise TravelPlannerError(
                "Gemini API quota or rate limit exceeded. Please wait a moment and try again, "
                "or check your Google AI Studio usage limits."
            ) from exc
        if status_code == 404 or "not found" in error_msg:
            raise TravelPlannerError(
                f"The configured Gemini model (`{selected_model}`) was not found or is "
                "unavailable. Check `GEMINI_MODEL` in your environment configuration."
            ) from exc
        if status_code and status_code >= 500:
            raise TravelPlannerError(
                "The Gemini service is temporarily unavailable. Please try again shortly."
            ) from exc

        raise TravelPlannerError(
            "Unable to complete the request due to a Gemini API error. Please try again."
        ) from exc
    except (httpx.HTTPError, ConnectionError, TimeoutError, OSError) as exc:
        raise TravelPlannerError(
            "Network error while contacting the Gemini API. Please check your internet "
            "connection and try again."
        ) from exc
    except Exception as exc:
        raise TravelPlannerError(
            "An unexpected error occurred while contacting Gemini. Please try again."
        ) from exc


def estimate_trip_cost(
    trip_inputs: dict[str, Any],
    client: Any | None = None,
    model_name: str | None = None,
) -> CostEstimate:
    """
    Stage A: Obtain an independent real-world INR cost breakdown from Gemini
    without passing `budget_inr` anywhere in the prompt or system instruction.
    """
    # Defensive copy containing ONLY non-budget trip fields
    budget_blind_inputs = {
        k: v for k, v in trip_inputs.items() if k != "budget_inr"
    }
    prompt = build_cost_estimation_prompt(budget_blind_inputs)
    system_instruction = (
        "You are WanderWise Cost Estimator, a realistic Indian & international travel cost analyst. "
        "Always return valid JSON matching the CostEstimate schema. "
        "Estimate honest, market-aligned INR expenses across all six categories solely from the "
        "route, travel dates, duration, nights, traveller count, travel style, and experience tier. "
        "Never assume a hidden spending target or invent absurd charges."
    )
    response = _call_gemini_json(
        prompt=prompt,
        system_instruction=system_instruction,
        response_schema=CostEstimate,
        temperature=0.0,
        client=client,
        model_name=model_name,
    )
    cost_estimate = parse_cost_estimate_response(response)
    if cost_estimate.to_breakdown().total_inr <= 0:
        raise TravelPlannerError(
            "Received a zero total cost estimate from Gemini. Please click 'Generate Again' to retry."
        )
    return cost_estimate


def generate_itinerary(
    trip_inputs: dict[str, Any],
    client: Any | None = None,
    model_name: str | None = None,
    cost_estimate: CostEstimate | None = None,
    cost_cache: dict[Any, Any] | None = None,
) -> TravelItinerary:
    """
    Two-stage itinerary pipeline:
      Stage A: Independent cost estimation (never sees user's budget).
      Stage B: Deterministic feasibility evaluation + itinerary/alternatives generation
               anchored strictly to Stage A's fixed costs.
    """
    stage_a_estimate = cost_estimate
    sig = get_estimation_signature(trip_inputs)
    if stage_a_estimate is None and cost_cache is not None and sig in cost_cache:
        cached_val = cost_cache[sig]
        stage_a_estimate = (
            cached_val
            if isinstance(cached_val, CostEstimate)
            else CostEstimate.model_validate(cached_val)
        )
    if stage_a_estimate is None:
        stage_a_estimate = estimate_trip_cost(
            trip_inputs=trip_inputs,
            client=client,
            model_name=model_name,
        )
        if cost_cache is not None:
            cost_cache[sig] = stage_a_estimate.model_dump()

    breakdown = stage_a_estimate.to_breakdown()
    feasibility_summary = evaluate_budget_breakdown(breakdown, trip_inputs)
    feasibility = feasibility_summary["feasibility"]
    est_total = int(feasibility_summary["estimated_total_inr"])

    stage_b_prompt = build_itinerary_prompt(
        trip_inputs=trip_inputs,
        cost_estimate=stage_a_estimate,
        feasibility_summary=feasibility_summary,
    )
    stage_b_system = (
        "You are WanderWise, a realistic and candid AI travel planner. "
        "Always return valid JSON matching the ItineraryNarrative schema. "
        "Respect the exact Stage A cost breakdown provided in the prompt: never inflate costs, "
        "never contradict the feasibility status, never fabricate a full multi-day schedule when "
        "status is 'insufficient', and never invent live fares, hotel rates, or live weather."
    )
    response = _call_gemini_json(
        prompt=stage_b_prompt,
        system_instruction=stage_b_system,
        response_schema=ItineraryNarrative,
        temperature=0.5,
        client=client,
        model_name=model_name,
    )
    narrative = parse_narrative_response(response)

    if feasibility != "insufficient" and not narrative.days:
        raise TravelPlannerError(
            "Gemini did not return the daily itinerary schedule. Please click 'Generate Again' to retry."
        )

    final_itinerary = TravelItinerary(
        destination_intro=narrative.destination_intro,
        budget_feasibility=feasibility,
        estimated_minimum_budget_inr=est_total,
        cost_assumptions=list(stage_a_estimate.cost_assumptions),
        infeasibility_reasons=list(narrative.infeasibility_reasons) if feasibility == "insufficient" else [],
        recommended_adjustments=list(narrative.recommended_adjustments),
        unused_budget_explanation=narrative.unused_budget_explanation if feasibility == "generous" else "",
        days=[] if feasibility == "insufficient" else list(narrative.days),
        budget_breakdown=breakdown,
        budget_assessment=narrative.budget_assessment,
        accommodation_suggestions=list(narrative.accommodation_suggestions),
        transportation_recommendations=list(narrative.transportation_recommendations),
        practical_tips=list(narrative.practical_tips),
        packing_checklist=list(narrative.packing_checklist),
    )
    return validate_itinerary_output(final_itinerary, trip_inputs)


# ---------------------------------------------------------------------------
# AI Travel Assistant, Interactive Map & Smart Packing Helpers
# ---------------------------------------------------------------------------
def parse_assistant_response(response: Any) -> AssistantReply:
    """Validate and convert a Gemini SDK response (or mock) into AssistantReply."""
    if response is None:
        raise TravelPlannerError("Received an empty response from the assistant. Please try again.")

    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, AssistantReply):
        return parsed_obj
    if isinstance(parsed_obj, dict):
        try:
            return AssistantReply.model_validate(parsed_obj)
        except ValidationError as exc:
            raise TravelPlannerError("Assistant returned an incomplete reply. Please try again.") from exc

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise TravelPlannerError("Assistant did not return any text. Please try again.")

    try:
        data = json.loads(_extract_json_payload(str(raw_text)))
        return AssistantReply.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise TravelPlannerError(
            "Could not parse the assistant's reply format. Please rephrase and try again."
        ) from exc


def ask_travel_assistant(
    user_message: str,
    itinerary: TravelItinerary,
    trip_inputs: dict[str, Any],
    chat_history: list[dict[str, str]] | None = None,
    client: Any | None = None,
    model_name: str | None = None,
) -> AssistantReply:
    """
    Answer a trip question or propose a day-level itinerary modification using Gemini.
    """
    clean_msg = user_message.strip()
    if not clean_msg:
        raise TravelPlannerError("Please enter a question or modification request.")

    history_lines = []
    for msg in (chat_history or [])[-6:]:
        role_label = "Traveller" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role_label}: {msg.get('content', '')}")
    history_text = "\n".join(history_lines) or "No prior messages."

    prompt = f"""
You are assisting a traveller with their current WanderWise trip plan.

Trip Context:
- Departure city: {trip_inputs['departure_city']}
- Destination: {trip_inputs['destination']}
- Travel dates: {trip_inputs['departure_date']} to {trip_inputs['return_date']}
- Duration: {trip_inputs['days']} day(s)
- Travellers: {trip_inputs['travellers']}
- Budget limit: ₹{trip_inputs['budget_inr']:,} INR ({trip_inputs['budget_preference']} mode)

Current Itinerary JSON:
{itinerary.model_dump_json()}

Recent Conversation:
{history_text}

Traveller's Latest Message:
{clean_msg}

Instructions:
1. If the traveller is asking a question (tips, transit, food, packing, customs, timing), answer clearly in `answer` and set `has_itinerary_modification` to false, `updated_day` to null, and `updated_budget_breakdown` to null.
2. If the traveller asks to modify an existing day (for example: "Make Day 2 more relaxed" or "Change Day 1 evening to a budget food tour"):
   - Set `has_itinerary_modification` to true.
   - Provide a concise `modification_summary`.
   - Provide the complete revised `updated_day` object with the exact existing `day_number`.
   - If the change increases or reduces trip expenses, provide an updated `updated_budget_breakdown` with all 6 non-negative integer INR categories (`intercity_transportation_inr`, `accommodation_inr`, `food_inr`, `local_transportation_inr`, `activities_sightseeing_inr`, `miscellaneous_inr`) keeping unchanged categories equal to the current estimate. Otherwise set `updated_budget_breakdown` to null.
   - Never inflate expenses to absorb available budget, and never fabricate live hotel prices, live flight fares, or live weather forecasts.
""".strip()

    system_instruction = (
        "You are WanderWise Assistant, a practical AI travel advisor. "
        "Always return valid JSON matching the requested AssistantReply schema. "
        "Do not invent live prices or real-time booking availability."
    )
    response = _call_gemini_json(
        prompt=prompt,
        system_instruction=system_instruction,
        response_schema=AssistantReply,
        temperature=0.5,
        client=client,
        model_name=model_name,
    )
    reply = parse_assistant_response(response)
    if reply.updated_budget_breakdown is not None:
        categories = (
            reply.updated_budget_breakdown.intercity_transportation_inr,
            reply.updated_budget_breakdown.accommodation_inr,
            reply.updated_budget_breakdown.food_inr,
            reply.updated_budget_breakdown.local_transportation_inr,
            reply.updated_budget_breakdown.activities_sightseeing_inr,
            reply.updated_budget_breakdown.miscellaneous_inr,
        )
        if any(c < 0 for c in categories):
            raise TravelPlannerError("Assistant returned negative budget values. Please retry.")
    return reply


def apply_itinerary_modification(
    itinerary: TravelItinerary,
    modification: dict[str, Any],
    trip_inputs: dict[str, Any],
) -> TravelItinerary:
    """
    Apply an accepted assistant modification to the itinerary and recalculate the budget.
    """
    updated_data = itinerary.model_dump()
    updated_day_raw = modification.get("updated_day")
    updated_budget_raw = modification.get("updated_budget_breakdown")

    day_cost_delta = 0
    if updated_day_raw:
        new_day = DayPlan.model_validate(updated_day_raw)
        replaced = False
        new_days: list[dict[str, Any]] = []
        for existing_day in updated_data["days"]:
            if existing_day["day_number"] == new_day.day_number:
                day_cost_delta = new_day.estimated_day_cost_inr - int(
                    existing_day["estimated_day_cost_inr"]
                )
                new_days.append(new_day.model_dump())
                replaced = True
            else:
                new_days.append(existing_day)
        if not replaced:
            raise TravelPlannerError(
                f"Cannot modify Day {new_day.day_number} because it is not in the current itinerary."
            )
        updated_data["days"] = new_days

    if updated_budget_raw:
        new_budget = BudgetBreakdown.model_validate(updated_budget_raw)
        updated_data["budget_breakdown"] = new_budget.model_dump()
    elif day_cost_delta != 0:
        # Adjust activities_sightseeing_inr by day delta if assistant omitted full breakdown
        current_act = int(updated_data["budget_breakdown"]["activities_sightseeing_inr"])
        updated_data["budget_breakdown"]["activities_sightseeing_inr"] = max(
            0, current_act + day_cost_delta
        )

    modified_itinerary = TravelItinerary.model_validate(updated_data)
    return validate_itinerary_output(modified_itinerary, trip_inputs)


def extract_itinerary_locations(
    itinerary: TravelItinerary, destination: str
) -> list[dict[str, str]]:
    """
    Extract unique attraction names and safe Google Maps URLs from itinerary days
    without inventing latitude/longitude coordinates.
    """
    locations: list[dict[str, str]] = []
    seen: set[str] = set()
    for day in itinerary.days:
        for attraction in day.recommended_attractions:
            clean_name = " ".join(str(attraction).split())
            key = clean_name.lower()
            if clean_name and key not in seen:
                seen.add(key)
                query = f"{clean_name}, {destination}"
                search_url = "https://www.google.com/maps/search/?" + urlencode(
                    {"api": "1", "query": query}
                )
                embed_url = "https://maps.google.com/maps?" + urlencode(
                    {"q": query, "z": 13, "output": "embed"}
                )
                locations.append(
                    {
                        "name": clean_name,
                        "day": f"Day {day.day_number}",
                        "search_url": search_url,
                        "embed_url": embed_url,
                    }
                )
    return locations


def get_packing_checklist(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> list[str]:
    """
    Return the itinerary's smart packing checklist, falling back to a tailored
    activity- and duration-aware list if the AI response omitted items.
    """
    items: list[str] = []
    seen: set[str] = set()
    for item in itinerary.packing_checklist:
        clean = " ".join(str(item).split())
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            items.append(clean)

    if items:
        return items

    days = int(trip_inputs["days"])
    interests = set(trip_inputs.get("interests", []))
    fallback = [
        "Government photo ID / passport and travel confirmations",
        f"Comfortable outfits for {days} day(s) plus 1 extra layer",
        "Broken-in walking shoes suitable for daily sightseeing",
        "Phone charger, power bank, and universal adapter (if needed)",
        "Personal toiletries, sunscreen, and basic first-aid/medications",
        "Reusable water bottle and compact daypack",
    ]
    if "Adventure" in interests or "Nature" in interests:
        fallback.append("Grip-friendly outdoor shoes and lightweight rain jacket")
    if "Relaxation" in interests:
        fallback.append("Swimwear, sunglasses, and comfortable resort/lounge wear")
    if "History" in interests or "Sightseeing" in interests:
        fallback.append("Modest scarf/cover-up for heritage or religious sites")
    if "Food" in interests or "Shopping" in interests:
        fallback.append("Foldable tote bag and small cash notes for local markets")
    return fallback


# ---------------------------------------------------------------------------
# Export Formatter
# ---------------------------------------------------------------------------
def format_itinerary_as_text(
    itinerary: TravelItinerary,
    trip_inputs: dict[str, Any],
    packing_checked: dict[str, bool] | None = None,
) -> str:
    """Format the generated itinerary into a clean plain-text document for download."""
    budget = itinerary.budget_breakdown
    summary = compute_budget_summary(itinerary, trip_inputs)
    estimated_total = summary["estimated_total_inr"]
    travellers = summary["travellers"]
    per_person_est = summary["per_person_estimated_inr"]
    user_budget = summary["user_budget_inr"]
    shortfall = summary["budget_shortfall_inr"]
    remaining = summary["remaining_budget_inr"]
    nights = int(trip_inputs.get("nights", max(0, int(trip_inputs["days"]) - 1)))

    lines = [
        "============================================================",
        "WANDERWISE – YOUR AI TRAVEL PLANNER",
        "============================================================",
        f"Departure City    : {trip_inputs['departure_city']}",
        f"Destination       : {trip_inputs['destination']}",
        f"Travel Dates      : {trip_inputs['departure_date']} to {trip_inputs['return_date']}",
        f"Duration          : {trip_inputs['days']} Day(s) / {nights} Night(s)",
        f"Travellers        : {travellers}",
        f"Travel Style      : {trip_inputs['travel_style']}",
        f"Budget Preference : {trip_inputs['budget_preference']}",
        f"Interests         : {', '.join(trip_inputs['interests'])}",
        f"Entered Budget    : INR {user_budget:,}",
    ]
    if trip_inputs.get("preferences"):
        lines.append(f"Preferences       : {trip_inputs['preferences']}")
    if trip_inputs.get("date_mismatch_note"):
        lines.append(f"Date Note         : {trip_inputs['date_mismatch_note']}")

    lines.extend(
        [
            "",
            "NOTE: All costs and schedules below are AI-generated planning estimates.",
            "They do not represent live hotel rates, real-time weather, or booking availability.",
            "",
            "------------------------------------------------------------",
            "DESTINATION INTRODUCTION",
            "------------------------------------------------------------",
            itinerary.destination_intro,
            "",
            "------------------------------------------------------------",
            "BUDGET BREAKDOWN (INDEPENDENT ESTIMATE IN INR)",
            "------------------------------------------------------------",
            f"Intercity Transportation   : INR {budget.intercity_transportation_inr:,}",
            f"Accommodation              : INR {budget.accommodation_inr:,}",
            f"Food                       : INR {budget.food_inr:,}",
            f"Local Transportation       : INR {budget.local_transportation_inr:,}",
            f"Activities & Sightseeing   : INR {budget.activities_sightseeing_inr:,}",
            f"Miscellaneous Expenses     : INR {budget.miscellaneous_inr:,}",
            f"Estimated Total (Group)    : INR {estimated_total:,}",
            f"Estimated Cost Per Person  : INR {per_person_est:,}",
            f"Budget Shortfall           : INR {shortfall:,}",
            f"Remaining Budget           : INR {remaining:,}",
            f"Budget Feasibility         : {summary['feasibility'].upper()}",
        ]
    )

    if itinerary.cost_assumptions:
        lines.append("\nCost Estimation Assumptions:")
        for item in itinerary.cost_assumptions:
            lines.append(f"- {item}")

    if itinerary.budget_assessment:
        lines.extend(["", f"Budget Assessment: {itinerary.budget_assessment}"])

    if itinerary.unused_budget_explanation:
        lines.extend(["", f"Unused Budget Note: {itinerary.unused_budget_explanation}"])

    if itinerary.infeasibility_reasons:
        lines.append("\nCost Drivers Exceeding Budget:")
        for reason in itinerary.infeasibility_reasons:
            lines.append(f"- {reason}")

    if itinerary.recommended_adjustments:
        lines.append("\nRecommended Adjustments:")
        for adj in itinerary.recommended_adjustments:
            lines.append(f"- {adj}")

    lines.extend(
        [
            "",
            "------------------------------------------------------------",
            "DAY-WISE SCHEDULE",
            "------------------------------------------------------------",
        ]
    )

    if not itinerary.days:
        lines.append(
            "No full day-by-day itinerary was generated because the entered budget "
            "is below the realistic minimum required for this trip."
        )
    else:
        for day in itinerary.days:
            lines.extend(
                [
                    f"\nDay {day.day_number}: {day.title}",
                    f"Estimated Day Expense (AI Estimate): INR {day.estimated_day_cost_inr:,}",
                    f"  Morning   : {day.morning}",
                    f"  Afternoon : {day.afternoon}",
                    f"  Evening   : {day.evening}",
                    f"  Attractions & Experiences : {', '.join(day.recommended_attractions) or 'N/A'}",
                    f"  Suggested Local Food      : {', '.join(day.suggested_local_food) or 'N/A'}",
                ]
            )

    if itinerary.accommodation_suggestions:
        lines.extend(
            [
                "",
                "------------------------------------------------------------",
                "ACCOMMODATION SUGGESTIONS",
                "------------------------------------------------------------",
            ]
        )
        for item in itinerary.accommodation_suggestions:
            lines.append(f"- {item}")

    if itinerary.transportation_recommendations:
        lines.extend(
            [
                "",
                "------------------------------------------------------------",
                "TRANSPORTATION RECOMMENDATIONS",
                "------------------------------------------------------------",
            ]
        )
        for item in itinerary.transportation_recommendations:
            lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "------------------------------------------------------------",
            "PRACTICAL TRAVEL TIPS",
            "------------------------------------------------------------",
        ]
    )
    for idx, tip in enumerate(itinerary.practical_tips, start=1):
        lines.append(f"{idx}. {tip}")

    checklist_items = get_packing_checklist(itinerary, trip_inputs)
    if checklist_items:
        lines.extend(
            [
                "",
                "------------------------------------------------------------",
                "SMART PACKING CHECKLIST",
                "------------------------------------------------------------",
            ]
        )
        checked_map = packing_checked or {}
        for item in checklist_items:
            mark = "x" if checked_map.get(item, False) else " "
            lines.append(f"[{mark}] {item}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Asset Loader (Local Images with Graceful Fallback)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_image_data_uri(filename: str) -> str | None:
    """Load a local image from assets/ as a base64 data URI, or None if unavailable."""
    image_path = ASSETS_DIR / filename
    if not image_path.is_file():
        return None
    try:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        ext = image_path.suffix.lstrip(".").lower() or "jpeg"
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        return f"data:image/{mime};base64,{encoded}"
    except OSError:
        return None


@st.cache_data(show_spinner=False)
def get_brand_logo_uri() -> str:
    """Return a crisp custom WanderWise compass-pin SVG logo as a data URI."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="44" height="44" viewBox="0 0 44 44" fill="none">
  <rect width="44" height="44" rx="12" fill="#14362D"/>
  <circle cx="22" cy="22" r="13.5" stroke="#FAF8F5" stroke-width="2.2" stroke-opacity="0.92"/>
  <path d="M22 10.5L26.2 21.8L22 20L17.8 21.8L22 10.5Z" fill="#E85D3F"/>
  <path d="M22 33.5L17.8 22.2L22 24L26.2 22.2L22 33.5Z" fill="#FAF8F5"/>
  <circle cx="22" cy="22" r="2.2" fill="#14362D" stroke="#FAF8F5" stroke-width="1.2"/>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply WanderWise's light editorial theme with high-contrast text across all elements."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            color-scheme: light;
            --ww-cream: #FAF8F5;
            --ww-surface: #FFFFFF;
            --ww-surface-soft: #F3EFE8;
            --ww-forest: #14362D;
            --ww-navy: #0F1E2E;
            --ww-muted: #4A5562;
            --ww-coral: #E85D3F;
            --ww-coral-hover: #D1492C;
            --ww-sage-bg: #EAF2EE;
            --ww-sage-text: #1B4D3E;
            --ww-border: #DFD8CE;
            --ww-input-bg: #FFFFFF;
            --ww-input-border: #C8BFB2;
            --ww-shadow: 0 10px 30px rgba(15, 30, 46, 0.06);
            --ww-shadow-hover: 0 16px 38px rgba(15, 30, 46, 0.11);
        }

        html {
            scroll-behavior: smooth;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main {
            background-color: var(--ww-cream) !important;
            color: var(--ww-navy) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        /* Hide default Streamlit footer/menu/header cleanly without overlapping navbar */
        #MainMenu,
        footer[data-testid="stFooter"],
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"] {
            display: none !important;
        }

        .main .block-container {
            max-width: 1180px;
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }

        /* ---------------- Global Light-Theme Contrast Safeguards ---------------- */
        .stMarkdown,
        .stMarkdown p,
        .stMarkdown li,
        .stMarkdown span,
        div[data-testid="stText"],
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li {
            color: var(--ww-navy);
        }

        div[data-testid="stWidgetLabel"],
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stWidgetLabel"] span,
        label {
            color: var(--ww-forest) !important;
            font-weight: 600 !important;
            opacity: 1 !important;
        }

        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p,
        .stCaption,
        small {
            color: var(--ww-muted) !important;
            opacity: 1 !important;
        }

        /* Tooltip / help (?) icons */
        div[data-testid="stTooltipIcon"] svg,
        div[data-testid="stTooltipHoverTarget"] svg,
        button[data-testid="stTooltipHoverTarget"] svg {
            color: var(--ww-muted) !important;
            stroke: var(--ww-muted) !important;
            opacity: 1 !important;
        }

        /* Text, Number, Date, Textarea inputs */
        div[data-testid="stTextInput"] div[data-baseweb="input"],
        div[data-testid="stNumberInput"] div[data-baseweb="input"],
        div[data-testid="stDateInput"] div[data-baseweb="input"],
        div[data-testid="stTextArea"] div[data-baseweb="textarea"] {
            background-color: var(--ww-input-bg) !important;
            border: 1px solid var(--ww-input-border) !important;
            border-radius: 10px !important;
            color: var(--ww-navy) !important;
        }

        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stDateInput"] input,
        div[data-testid="stTextArea"] textarea {
            background-color: var(--ww-input-bg) !important;
            color: var(--ww-navy) !important;
            -webkit-text-fill-color: var(--ww-navy) !important;
            caret-color: var(--ww-forest) !important;
        }

        div[data-testid="stTextInput"] input::placeholder,
        div[data-testid="stNumberInput"] input::placeholder,
        div[data-testid="stDateInput"] input::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder {
            color: #6B7280 !important;
            -webkit-text-fill-color: #6B7280 !important;
            opacity: 1 !important;
        }

        div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
        div[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within,
        div[data-testid="stDateInput"] div[data-baseweb="input"]:focus-within,
        div[data-testid="stTextArea"] div[data-baseweb="textarea"]:focus-within {
            border-color: var(--ww-forest) !important;
            box-shadow: 0 0 0 2px rgba(20, 54, 45, 0.14) !important;
        }

        /* Number input +/- buttons and date icon */
        div[data-testid="stNumberInput"] button,
        div[data-testid="stDateInput"] svg {
            color: var(--ww-forest) !important;
            fill: var(--ww-forest) !important;
            background-color: var(--ww-surface-soft) !important;
        }

        div[data-testid="stNumberInput"] button:hover {
            background-color: var(--ww-sage-bg) !important;
        }

        div[data-testid="stDateInput"] svg {
            background-color: transparent !important;
        }

        /* Radio buttons (Travel Style & Budget Preference) */
        div[data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.55rem;
        }

        div[data-testid="stRadio"] label[data-baseweb="radio"] {
            background-color: #FAF8F5 !important;
            border: 1px solid var(--ww-border) !important;
            border-radius: 10px !important;
            padding: 0.45rem 0.85rem !important;
            margin-right: 0 !important;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }

        div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
            border-color: var(--ww-forest) !important;
            background-color: var(--ww-sage-bg) !important;
        }

        div[data-testid="stRadio"] label[data-baseweb="radio"] p,
        div[data-testid="stRadio"] label[data-baseweb="radio"] span,
        div[data-testid="stRadio"] label[data-baseweb="radio"] div {
            color: var(--ww-navy) !important;
            font-weight: 600 !important;
            opacity: 1 !important;
        }

        /* Slider labels and tick numbers */
        div[data-testid="stSlider"] div[data-testid="stTickBarMin"],
        div[data-testid="stSlider"] div[data-testid="stTickBarMax"],
        div[data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: var(--ww-forest) !important;
            font-weight: 600 !important;
        }

        /* Multiselect & Dropdown controls + Popover menus */
        div[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background-color: var(--ww-input-bg) !important;
            border: 1px solid var(--ww-input-border) !important;
            border-radius: 10px !important;
            color: var(--ww-navy) !important;
        }

        div[data-testid="stMultiSelect"] input,
        div[data-testid="stMultiSelect"] span,
        div[data-testid="stSelectbox"] span {
            color: var(--ww-navy) !important;
        }

        div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
            background-color: var(--ww-sage-bg) !important;
            color: var(--ww-forest) !important;
            border: 1px solid #C4D9CE !important;
            font-weight: 600 !important;
        }

        div[data-testid="stMultiSelect"] span[data-baseweb="tag"] span,
        div[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg {
            color: var(--ww-forest) !important;
            fill: var(--ww-forest) !important;
        }

        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul[role="listbox"],
        ul[role="listbox"] {
            background-color: #FFFFFF !important;
            color: var(--ww-navy) !important;
            border: 1px solid var(--ww-border) !important;
        }

        ul[role="listbox"] li[role="option"],
        ul[role="listbox"] li[role="option"] span,
        ul[role="listbox"] li[role="option"] div {
            background-color: #FFFFFF !important;
            color: var(--ww-navy) !important;
        }

        ul[role="listbox"] li[role="option"]:hover {
            background-color: var(--ww-sage-bg) !important;
            color: var(--ww-forest) !important;
        }

        /* Calendar Popover */
        div[data-baseweb="calendar"] {
            background-color: #FFFFFF !important;
            color: var(--ww-navy) !important;
        }
        div[data-baseweb="calendar"] button,
        div[data-baseweb="calendar"] div,
        div[data-baseweb="calendar"] span {
            color: var(--ww-navy) !important;
        }

        /* Metrics & Progress */
        div[data-testid="stMetric"] {
            background: var(--ww-surface) !important;
            border: 1px solid var(--ww-border) !important;
            border-radius: 14px !important;
            padding: 0.95rem 1.15rem !important;
            box-shadow: 0 4px 14px rgba(15, 30, 46, 0.04) !important;
        }

        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            color: var(--ww-muted) !important;
            font-weight: 600 !important;
        }

        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] div {
            color: var(--ww-forest) !important;
            font-weight: 700 !important;
        }

        div[data-testid="stProgress"] p {
            color: var(--ww-forest) !important;
            font-weight: 600 !important;
        }

        /* Checkboxes (Smart Packing Checklist) */
        div[data-testid="stCheckbox"] label,
        div[data-testid="stCheckbox"] label p,
        div[data-testid="stCheckbox"] label span {
            color: var(--ww-navy) !important;
            font-weight: 500 !important;
            opacity: 1 !important;
        }

        /* Interactive Map & Packing Checklist Cards */
        .ww-map-frame {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 6px 20px rgba(15, 30, 46, 0.05);
            margin-bottom: 0.75rem;
        }

        .ww-checklist-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 4px 16px rgba(15, 30, 46, 0.04);
            margin-bottom: 1rem;
        }

        /* AI Travel Assistant Chat */
        .ww-chat-box {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 4px 16px rgba(15, 30, 46, 0.04);
            margin-bottom: 0.85rem;
        }

        .ww-chat-msg {
            border-radius: 12px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.6rem;
            font-size: 0.92rem;
            line-height: 1.55;
            color: var(--ww-navy);
        }

        .ww-chat-user {
            background: var(--ww-sage-bg);
            border: 1px solid #C8DDD2;
        }

        .ww-chat-assistant {
            background: #FAF8F5;
            border: 1px solid var(--ww-border);
        }

        .ww-chat-role {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ww-forest);
            margin-bottom: 0.2rem;
        }

        /* Alerts */
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div {
            color: var(--ww-navy) !important;
        }

        /* ---------------- Navigation Bar ---------------- */
        .ww-navbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            background: #FFFFFF;
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            padding: 0.85rem 1.4rem;
            margin-bottom: 1.75rem;
            box-shadow: 0 4px 18px rgba(15, 30, 46, 0.04);
        }

        .ww-brand {
            display: inline-flex;
            align-items: center;
            gap: 0.75rem;
            text-decoration: none !important;
            flex-shrink: 0;
        }

        .ww-brand-img {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            display: block;
            flex-shrink: 0;
            box-shadow: 0 4px 12px rgba(20, 54, 45, 0.18);
        }

        .ww-brand-text {
            display: flex;
            flex-direction: column;
            line-height: 1.08;
        }

        .ww-brand-name {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.48rem;
            font-weight: 700;
            color: var(--ww-forest) !important;
            letter-spacing: -0.02em;
        }

        .ww-brand-sub {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.11em;
            color: var(--ww-coral) !important;
            margin-top: 0.14rem;
        }

        .ww-nav-links {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
        }

        .ww-nav-links a {
            color: var(--ww-navy) !important;
            text-decoration: none !important;
            font-size: 0.92rem;
            font-weight: 600;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            transition: background-color 0.2s ease, color 0.2s ease;
        }

        .ww-nav-links a:hover {
            background-color: var(--ww-sage-bg);
            color: var(--ww-forest) !important;
        }

        /* ---------------- Hero Section ---------------- */
        .ww-hero {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 24px;
            padding: 2rem;
            margin-bottom: 2.4rem;
            box-shadow: var(--ww-shadow);
            display: grid;
            grid-template-columns: 1.08fr 0.92fr;
            gap: 2.2rem;
            align-items: center;
        }

        .ww-trust-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: var(--ww-sage-bg);
            color: var(--ww-sage-text);
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            margin-bottom: 1.1rem;
        }

        .ww-trust-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--ww-coral);
            display: inline-block;
        }

        .ww-hero-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(2.1rem, 3.6vw, 3.15rem);
            line-height: 1.1;
            font-weight: 700;
            color: var(--ww-forest);
            margin: 0 0 1rem 0;
            letter-spacing: -0.025em;
        }

        .ww-hero-subtitle {
            font-size: 1.06rem;
            line-height: 1.65;
            color: var(--ww-muted);
            margin: 0 0 1.65rem 0;
            max-width: 520px;
        }

        .ww-hero-actions {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .ww-cta-primary {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: var(--ww-coral);
            color: #FFFFFF !important;
            text-decoration: none !important;
            font-weight: 600;
            font-size: 0.98rem;
            padding: 0.85rem 1.6rem;
            border-radius: 12px;
            box-shadow: 0 8px 20px rgba(232, 93, 63, 0.28);
            transition: transform 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;
        }

        .ww-cta-primary:hover {
            background: var(--ww-coral-hover);
            transform: translateY(-2px);
            box-shadow: 0 12px 24px rgba(232, 93, 63, 0.34);
        }

        .ww-cta-secondary {
            display: inline-flex;
            align-items: center;
            color: var(--ww-forest) !important;
            text-decoration: none !important;
            font-weight: 600;
            font-size: 0.94rem;
            padding: 0.8rem 1.1rem;
            border-radius: 12px;
            border: 1px solid var(--ww-border);
            background: var(--ww-cream);
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }

        .ww-cta-secondary:hover {
            background: var(--ww-surface-soft);
            border-color: #D5CEC3;
        }

        .ww-hero-media {
            position: relative;
            border-radius: 18px;
            overflow: hidden;
            height: 370px;
            background: linear-gradient(135deg, #14362D 0%, #2A6F62 55%, #E88B5A 100%);
            box-shadow: 0 12px 28px rgba(15, 30, 46, 0.12);
        }

        .ww-hero-media img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.5s ease;
        }

        .ww-hero-media:hover img {
            transform: scale(1.03);
        }

        .ww-hero-badge {
            position: absolute;
            left: 1rem;
            bottom: 1rem;
            right: 1rem;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 12px;
            padding: 0.75rem 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            font-size: 0.84rem;
            color: var(--ww-navy);
            box-shadow: 0 6px 18px rgba(15, 30, 46, 0.12);
        }

        .ww-hero-badge strong {
            color: var(--ww-forest);
            display: block;
            font-size: 0.9rem;
        }

        .ww-hero-badge span {
            color: var(--ww-muted);
            font-size: 0.8rem;
        }

        /* ---------------- Section Headings ---------------- */
        .ww-section-header {
            margin-top: 0.5rem;
            margin-bottom: 1.2rem;
        }

        .ww-section-eyebrow {
            text-transform: uppercase;
            letter-spacing: 0.09em;
            font-size: 0.74rem;
            font-weight: 700;
            color: var(--ww-coral);
            margin-bottom: 0.3rem;
        }

        .ww-section-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }

        .ww-section-sub {
            font-size: 0.98rem;
            color: var(--ww-muted);
            margin: 0;
        }

        /* ---------------- Destination Inspiration Cards ---------------- */
        .ww-dest-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 18px;
            overflow: hidden;
            margin-bottom: 0.5rem;
            box-shadow: 0 6px 20px rgba(15, 30, 46, 0.05);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }

        .ww-dest-card:hover {
            transform: translateY(-4px);
            box-shadow: var(--ww-shadow-hover);
        }

        .ww-dest-photo-wrap {
            position: relative;
            height: 175px;
            overflow: hidden;
        }

        .ww-dest-photo-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.45s ease;
        }

        .ww-dest-card:hover .ww-dest-photo-wrap img {
            transform: scale(1.06);
        }

        .ww-dest-region {
            position: absolute;
            top: 0.75rem;
            left: 0.75rem;
            background: rgba(255, 255, 255, 0.94);
            color: var(--ww-forest);
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
        }

        .ww-dest-body {
            padding: 1rem 1.05rem 0.95rem 1.05rem;
            min-height: 108px;
        }

        .ww-dest-name {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.22rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin: 0 0 0.35rem 0;
        }

        .ww-dest-tagline {
            font-size: 0.87rem;
            line-height: 1.48;
            color: var(--ww-muted);
            margin: 0;
        }

        /* Secondary buttons (Destination card CTA + Generate Again) */
        .stButton > button[kind="secondary"] {
            background-color: var(--ww-surface) !important;
            color: var(--ww-forest) !important;
            border: 1px solid var(--ww-input-border) !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.58rem 0.95rem !important;
            transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease;
        }

        .stButton > button[kind="secondary"]:hover {
            background-color: var(--ww-sage-bg) !important;
            color: var(--ww-forest) !important;
            border-color: var(--ww-forest) !important;
        }

        /* ---------------- Planner Form Card ---------------- */
        div[data-testid="stForm"] {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 22px;
            padding: 1.85rem 2rem 1.95rem 2rem;
            box-shadow: var(--ww-shadow);
            margin-bottom: 2.2rem;
        }

        .ww-form-group-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ww-forest);
            border-bottom: 1px solid var(--ww-border);
            padding-bottom: 0.45rem;
            margin: 0.25rem 0 0.95rem 0;
        }

        .ww-budget-helper {
            background: #FAF8F5;
            border: 1px solid var(--ww-border);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            margin-top: 0.35rem;
            margin-bottom: 0.9rem;
            font-size: 0.84rem;
            color: var(--ww-muted);
            line-height: 1.5;
        }

        .ww-budget-helper strong {
            color: var(--ww-forest);
        }

        /* Primary Submit CTA Button */
        div[data-testid="stFormSubmitButton"] > button {
            background-color: var(--ww-coral) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            padding: 0.8rem 1.5rem !important;
            margin-top: 0.4rem !important;
            box-shadow: 0 8px 20px rgba(232, 93, 63, 0.26) !important;
            transition: background-color 0.2s ease, transform 0.2s ease !important;
        }

        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: var(--ww-coral-hover) !important;
            transform: translateY(-1px);
        }

        div[data-testid="stFormSubmitButton"] > button p {
            color: #FFFFFF !important;
        }

        /* Download button styling */
        div[data-testid="stDownloadButton"] > button {
            background-color: var(--ww-forest) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.65rem 1.2rem !important;
            transition: background-color 0.2s ease, transform 0.2s ease !important;
        }

        div[data-testid="stDownloadButton"] > button:hover {
            background-color: #0E2922 !important;
            transform: translateY(-1px);
        }

        div[data-testid="stDownloadButton"] > button p {
            color: #FFFFFF !important;
        }

        /* ---------------- Generated Itinerary Cards ---------------- */
        .ww-notice-banner {
            background: #FFF8EF;
            border: 1px solid #EED4B4;
            color: #6E4216;
            border-radius: 12px;
            padding: 0.82rem 1.1rem;
            font-size: 0.88rem;
            line-height: 1.5;
            margin-bottom: 1.2rem;
        }

        .ww-summary-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 20px;
            padding: 1.65rem 1.85rem;
            margin-bottom: 1.35rem;
            box-shadow: var(--ww-shadow);
        }

        .ww-summary-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.9rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin: 0;
        }

        .ww-meta-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.65rem;
        }

        .ww-pill {
            background: var(--ww-sage-bg);
            color: var(--ww-sage-text);
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
        }

        .ww-pill-warm {
            background: #FDECE7;
            color: #B43D22;
        }

        .ww-summary-intro {
            font-size: 0.99rem;
            line-height: 1.65;
            color: var(--ww-navy);
            margin: 0.85rem 0 0 0;
        }

        .ww-budget-assessment {
            background: #F4F8F6;
            border: 1px solid #CFE0D7;
            border-left: 4px solid var(--ww-forest);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-top: 0.85rem;
            margin-bottom: 0.75rem;
            color: var(--ww-navy);
            font-size: 0.91rem;
            line-height: 1.55;
        }

        .ww-budget-assessment-warn {
            background: #FFF6F4;
            border-color: #F3C8BE;
            border-left-color: var(--ww-coral);
        }

        /* Budget Cards */
        .ww-budget-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 14px;
            padding: 1rem 1.05rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 14px rgba(15, 30, 46, 0.04);
        }

        .ww-budget-cat {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--ww-muted);
            margin-bottom: 0.25rem;
        }

        .ww-budget-amt {
            font-size: 1.18rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin-bottom: 0.35rem;
        }

        .ww-budget-bar-bg {
            width: 100%;
            height: 6px;
            background: #EFECE6;
            border-radius: 999px;
            overflow: hidden;
        }

        .ww-budget-bar-fill {
            height: 100%;
            background: var(--ww-coral);
            border-radius: 999px;
        }

        .ww-budget-share {
            font-size: 0.75rem;
            color: var(--ww-muted);
            margin-top: 0.3rem;
        }

        /* Day Expanders */
        div[data-testid="stExpander"] {
            background: var(--ww-surface) !important;
            border: 1px solid var(--ww-border) !important;
            border-radius: 16px !important;
            margin-bottom: 0.85rem !important;
            box-shadow: 0 4px 16px rgba(15, 30, 46, 0.04) !important;
            overflow: hidden;
        }

        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary p,
        div[data-testid="stExpander"] summary svg {
            color: var(--ww-forest) !important;
            font-weight: 700 !important;
            font-size: 1.01rem !important;
        }

        .ww-time-slot {
            background: #FAF8F5;
            border: 1px solid #E6DFD3;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }

        .ww-time-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ww-coral);
            margin-bottom: 0.4rem;
        }

        .ww-time-text {
            font-size: 0.92rem;
            line-height: 1.55;
            color: var(--ww-navy);
            margin: 0;
        }

        .ww-detail-box {
            background: #FAF8F5;
            border: 1px solid #ECE6DC;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-top: 0.65rem;
        }

        .ww-detail-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin-bottom: 0.45rem;
        }

        .ww-tag-list {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }

        .ww-tag {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            color: var(--ww-navy);
            font-size: 0.82rem;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
        }

        /* ---------------- Make Your Trip Happen (Booking Shortcuts) ---------------- */
        .ww-booking-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
        }

        .ww-booking-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            padding: 1.2rem 1.2rem 1.15rem 1.2rem;
            box-shadow: 0 6px 20px rgba(15, 30, 46, 0.05);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.22s ease, box-shadow 0.22s ease;
        }

        .ww-booking-card:hover {
            transform: translateY(-3px);
            box-shadow: var(--ww-shadow-hover);
        }

        .ww-booking-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ww-coral);
            margin-bottom: 0.35rem;
        }

        .ww-booking-title {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin: 0 0 0.4rem 0;
        }

        .ww-booking-desc {
            font-size: 0.85rem;
            line-height: 1.5;
            color: var(--ww-muted);
            margin: 0 0 1rem 0;
        }

        .ww-booking-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.35rem;
            background: var(--ww-forest);
            color: #FFFFFF !important;
            text-decoration: none !important;
            font-size: 0.86rem;
            font-weight: 600;
            padding: 0.62rem 0.9rem;
            border-radius: 10px;
            transition: background-color 0.2s ease, transform 0.2s ease;
        }

        .ww-booking-btn:hover {
            background: #0D261F;
            color: #FFFFFF !important;
        }

        .ww-booking-btn-accent {
            background: var(--ww-coral);
        }

        .ww-booking-btn-accent:hover {
            background: var(--ww-coral-hover);
        }

        .ww-map-attractions {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }

        .ww-map-attractions-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin-bottom: 0.55rem;
        }

        .ww-map-chip {
            display: inline-flex;
            align-items: center;
            background: var(--ww-cream);
            border: 1px solid var(--ww-border);
            color: var(--ww-forest) !important;
            text-decoration: none !important;
            font-size: 0.81rem;
            font-weight: 600;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            margin: 0.2rem 0.35rem 0.2rem 0;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }

        .ww-map-chip:hover {
            background: var(--ww-sage-bg);
            border-color: var(--ww-forest);
        }

        /* Tips, Recommendations & About Cards */
        .ww-info-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-left: 4px solid var(--ww-forest);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            font-size: 0.92rem;
            line-height: 1.5;
            color: var(--ww-navy);
        }

        .ww-about-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.15rem;
            margin-top: 1rem;
            margin-bottom: 2.2rem;
        }

        .ww-about-card {
            background: var(--ww-surface);
            border: 1px solid var(--ww-border);
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 4px 16px rgba(15, 30, 46, 0.04);
        }

        .ww-about-step {
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--ww-coral);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
        }

        .ww-about-card h4 {
            font-family: 'Fraunces', Georgia, serif;
            color: var(--ww-forest);
            font-size: 1.1rem;
            margin: 0 0 0.4rem 0;
        }

        .ww-about-card p {
            color: var(--ww-muted);
            font-size: 0.89rem;
            line-height: 1.55;
            margin: 0;
        }

        .ww-empty-itinerary {
            background: var(--ww-surface);
            border: 1px dashed #CFC6B8;
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            color: var(--ww-muted);
            font-size: 0.94rem;
            margin-bottom: 2rem;
            text-align: center;
        }

        /* ---------------- Footer ---------------- */
        .ww-footer {
            border-top: 1px solid var(--ww-border);
            padding-top: 1.65rem;
            margin-top: 1rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1.25rem;
            color: var(--ww-muted);
            font-size: 0.86rem;
        }

        .ww-footer-brand {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--ww-forest);
            margin-bottom: 0.3rem;
        }

        .ww-footer-disclaimer {
            max-width: 520px;
            line-height: 1.55;
        }

        /* ---------------- Responsive Adjustments ---------------- */
        @media (max-width: 980px) {
            .ww-booking-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 900px) {
            .ww-hero {
                grid-template-columns: 1fr;
                padding: 1.4rem;
                gap: 1.4rem;
            }
            .ww-hero-media {
                height: 250px;
            }
            .ww-about-grid {
                grid-template-columns: 1fr;
            }
            div[data-testid="stForm"] {
                padding: 1.25rem;
            }
        }

        @media (max-width: 600px) {
            .ww-booking-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar() -> None:
    """Render the clean WanderWise top navigation bar with high-contrast brand logo."""
    logo_uri = get_brand_logo_uri()
    st.markdown(
        f"""
        <div id="home"></div>
        <nav class="ww-navbar" aria-label="Primary Navigation">
            <a href="#home" class="ww-brand">
                <img src="{logo_uri}" alt="WanderWise compass logo" class="ww-brand-img" />
                <span class="ww-brand-text">
                    <span class="ww-brand-name">WanderWise</span>
                    <span class="ww-brand-sub">AI Travel Planner</span>
                </span>
            </a>
            <div class="ww-nav-links">
                <a href="#home">Home</a>
                <a href="#plan-trip">Plan a Trip</a>
                <a href="#my-itinerary">My Itinerary</a>
                <a href="#about">About</a>
            </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the startup-style hero section with travel photography and CTA."""
    hero_uri = load_image_data_uri("hero_travel.jpg")
    media_html = (
        f'<img src="{hero_uri}" alt="Sunlit coastal village overlooking turquoise bay" />'
        if hero_uri
        else ""
    )

    st.markdown(
        f"""
        <section class="ww-hero">
            <div>
                <div class="ww-trust-pill">
                    <span class="ww-trust-dot"></span>
                    AI-powered personalized travel planning
                </div>
                <h1 class="ww-hero-title">Your next adventure starts here.</h1>
                <p class="ww-hero-subtitle">
                    Discover extraordinary destinations and let AI create a travel
                    experience tailored just for you.
                </p>
                <div class="ww-hero-actions">
                    <a href="#plan-trip" class="ww-cta-primary">Plan My Trip &rarr;</a>
                    <a href="#get-inspired" class="ww-cta-secondary">Explore Destinations</a>
                </div>
            </div>
            <div class="ww-hero-media">
                {media_html}
                <div class="ww-hero-badge">
                    <div>
                        <strong>Day-by-Day Schedules</strong>
                        <span>Tailored pacing, dining &amp; INR estimates</span>
                    </div>
                    <span class="ww-pill">1–15 Days</span>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_popular_destinations() -> None:
    """Render the 'Get Inspired' destination cards that populate the destination input."""
    st.markdown(
        """
        <div id="get-inspired"></div>
        <div class="ww-section-header">
            <div class="ww-section-eyebrow">Curated Destinations</div>
            <h2 class="ww-section-title">Get Inspired</h2>
            <p class="ww-section-sub">
                Select a destination below to pre-fill your trip planner and customize your itinerary.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(4, gap="medium")
    for col, dest in zip(cols, FEATURED_DESTINATIONS):
        with col:
            img_uri = load_image_data_uri(dest["image"])
            img_tag = (
                f'<img src="{img_uri}" alt="{html.escape(dest["name"])} travel destination" />'
                if img_uri
                else ""
            )
            st.markdown(
                f"""
                <div class="ww-dest-card">
                    <div class="ww-dest-photo-wrap" style="background: {dest['fallback_gradient']};">
                        {img_tag}
                        <span class="ww-dest-region">{html.escape(dest['region'])}</span>
                    </div>
                    <div class="ww-dest-body">
                        <h3 class="ww-dest-name">{html.escape(dest['name'])}</h3>
                        <p class="ww-dest-tagline">{html.escape(dest['tagline'])}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Plan {dest['name']} →",
                key=f"inspire_{dest['name'].lower()}",
                use_container_width=True,
            ):
                st.session_state["destination_input"] = dest["name"]
                st.session_state["selected_destination_notice"] = dest["name"]


def render_budget_section(
    itinerary: TravelItinerary,
    trip_inputs: dict[str, Any],
) -> None:
    """Display Stage A independent cost breakdown (6 categories) and Stage B feasibility."""
    budget = itinerary.budget_breakdown
    summary = compute_budget_summary(itinerary, trip_inputs)
    target_budget_inr = summary["user_budget_inr"]
    estimated_total = summary["estimated_total_inr"]
    per_person_estimated = summary["per_person_estimated_inr"]
    shortfall = summary["budget_shortfall_inr"]
    remaining = summary["remaining_budget_inr"]
    feasibility = summary["feasibility"]
    nights = int(trip_inputs.get("nights", max(0, int(trip_inputs["days"]) - 1)))

    st.markdown(
        """
        <div class="ww-section-header" style="margin-top: 1.5rem;">
            <div class="ww-section-eyebrow">Financial Overview</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">Independent Trip Cost Estimate &amp; Budget Feasibility</h3>
            <p class="ww-section-sub">
                Stage A estimates real-world group expenses from your route, nights, and experience tier; Stage B compares that total against your entered budget.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if feasibility == "insufficient":
        reasons_html = "".join(
            f"<li>{html.escape(r)}</li>" for r in itinerary.infeasibility_reasons
        )
        adjustments_html = "".join(
            f"<li>{html.escape(a)}</li>" for a in itinerary.recommended_adjustments
        )
        st.markdown(
            f"""
            <div class="ww-budget-assessment ww-budget-assessment-warn">
                <strong>Budget Shortfall for Your {trip_inputs['days']}-Day / {nights}-Night Trip</strong><br/>
                Your entered budget of <strong>₹{target_budget_inr:,}</strong> falls short by
                <strong>₹{shortfall:,}</strong> against the independent estimated trip cost of
                <strong>₹{estimated_total:,}</strong> (about <strong>₹{per_person_estimated:,}</strong>
                per person for {summary['travellers']} traveller(s) under {html.escape(trip_inputs['travel_style'])} / {html.escape(trip_inputs['budget_preference'])}).
                {f'<div style="margin-top:0.5rem;"><strong>Key cost drivers:</strong><ul style="margin:0.25rem 0 0 1.2rem;">{reasons_html}</ul></div>' if reasons_html else ''}
                {f'<div style="margin-top:0.5rem;"><strong>Realistic alternatives:</strong><ul style="margin:0.25rem 0 0 1.2rem;">{adjustments_html}</ul></div>' if adjustments_html else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

    summary_cols = st.columns(4, gap="small")
    summary_cols[0].metric("Entered Budget", f"₹{target_budget_inr:,}")
    summary_cols[1].metric("Estimated Total (Group)", f"₹{estimated_total:,}")
    summary_cols[2].metric("Estimated Per Person", f"₹{per_person_estimated:,}")
    if shortfall > 0:
        summary_cols[3].metric("Budget Shortfall", f"₹{shortfall:,}")
    else:
        summary_cols[3].metric("Remaining Budget", f"₹{remaining:,}")

    categories = [
        ("Intercity Transportation", budget.intercity_transportation_inr),
        ("Accommodation", budget.accommodation_inr),
        ("Food", budget.food_inr),
        ("Local Transportation", budget.local_transportation_inr),
        ("Activities & Sightseeing", budget.activities_sightseeing_inr),
        ("Miscellaneous Expenses", budget.miscellaneous_inr),
    ]

    denominator = estimated_total if estimated_total > 0 else 1
    for row_start in (0, 3):
        cat_cols = st.columns(3, gap="medium")
        for col, (label, amount) in zip(cat_cols, categories[row_start : row_start + 3]):
            share_pct = round((amount / denominator) * 100) if estimated_total > 0 else 0
            bar_width = min(max(share_pct, 0), 100)
            with col:
                st.markdown(
                    f"""
                    <div class="ww-budget-card">
                        <div class="ww-budget-cat">{html.escape(label)}</div>
                        <div class="ww-budget-amt">₹{amount:,}</div>
                        <div class="ww-budget-bar-bg">
                            <div class="ww-budget-bar-fill" style="width: {bar_width}%;"></div>
                        </div>
                        <div class="ww-budget-share">{share_pct}% of est. total</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if shortfall > 0 and estimated_total > 0:
        coverage_ratio = min(max(target_budget_inr / estimated_total, 0.0), 1.0)
        coverage_pct = round((target_budget_inr / estimated_total) * 100)
        st.progress(
            coverage_ratio,
            text=(
                f"Entered budget covers {coverage_pct}% of estimated ₹{estimated_total:,} "
                f"trip cost (Shortfall: ₹{shortfall:,})"
            ),
        )
    elif target_budget_inr > 0:
        ratio = min(max(estimated_total / target_budget_inr, 0.0), 1.0)
        pct = round((estimated_total / target_budget_inr) * 100)
        st.progress(
            ratio,
            text=(
                f"Estimated trip cost uses {pct}% of entered ₹{target_budget_inr:,} budget "
                f"(Remaining: ₹{remaining:,})"
            ),
        )

    if itinerary.cost_assumptions:
        assumptions_items = "".join(
            f"<li>{html.escape(item)}</li>" for item in itinerary.cost_assumptions
        )
        st.markdown(
            f"""
            <div class="ww-budget-assessment">
                <strong>Estimation Basis (Independent Stage A Assumptions):</strong>
                <ul style="margin:0.35rem 0 0 1.2rem;">{assumptions_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if itinerary.budget_assessment:
        warn_cls = " ww-budget-assessment-warn" if feasibility == "insufficient" else ""
        st.markdown(
            f"""
            <div class="ww-budget-assessment{warn_cls}">
                <strong>Budget Feasibility Assessment ({html.escape(trip_inputs['budget_preference'])}):</strong>
                {html.escape(itinerary.budget_assessment)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if itinerary.unused_budget_explanation:
        st.markdown(
            f"""
            <div class="ww-budget-assessment">
                <strong>Remaining Budget Note:</strong>
                {html.escape(itinerary.unused_budget_explanation)}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_interactive_map(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> None:
    """Display extracted itinerary attractions on an interactive map with Google Maps links."""
    destination = trip_inputs["destination"]
    locations = extract_itinerary_locations(itinerary, destination)

    st.markdown(
        """
        <div id="interactive-map"></div>
        <div class="ww-section-header" style="margin-top: 1.75rem;">
            <div class="ww-section-eyebrow">Explore Visually</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">Interactive Destination Map</h3>
            <p class="ww-section-sub">
                Select any attraction from your itinerary to preview it on the map or open directions in Google Maps.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dest_embed_url = "https://maps.google.com/maps?" + urlencode(
        {"q": destination, "z": 12, "output": "embed"}
    )
    dest_search_url = "https://www.google.com/maps/search/?" + urlencode(
        {"api": "1", "query": destination}
    )

    options = [f"{destination} (Overview)"] + [
        f"{loc['name']} ({loc['day']})" for loc in locations
    ]
    selected_label = st.selectbox(
        "Focus map on",
        options=options,
        index=0,
        key="map_focus_select",
        help="Switch between the overall destination and specific attractions from your itinerary.",
    )

    active_embed_url = dest_embed_url
    active_search_url = dest_search_url
    active_title = destination
    if selected_label != options[0]:
        idx = options.index(selected_label) - 1
        chosen_loc = locations[idx]
        active_embed_url = chosen_loc["embed_url"]
        active_search_url = chosen_loc["search_url"]
        active_title = chosen_loc["name"]

    st.markdown('<div class="ww-map-frame">', unsafe_allow_html=True)
    if hasattr(st, "iframe"):
        st.iframe(active_embed_url, height=360)
    else:
        components.iframe(active_embed_url, height=360, scrolling=False)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        f'<a href="{html.escape(active_search_url)}" target="_blank" rel="noopener noreferrer" class="ww-map-chip">'
        f'Open "{html.escape(active_title)}" in Google Maps &#8599;</a>',
        unsafe_allow_html=True,
    )

    if locations:
        chips_html = "".join(
            f'<a href="{html.escape(loc["search_url"])}" target="_blank" rel="noopener noreferrer" class="ww-map-chip">'
            f'{html.escape(loc["name"])} ({html.escape(loc["day"])}) &#8599;</a>'
            for loc in locations
        )
        st.markdown(
            f"""
            <div class="ww-map-attractions" style="margin-top: 0.6rem;">
                <div class="ww-map-attractions-title">Extracted Attractions ({len(locations)}) &mdash; Open in Google Maps</div>
                <div>{chips_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_packing_checklist(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> None:
    """Render an interactive session-persistent Smart Packing Checklist."""
    items = get_packing_checklist(itinerary, trip_inputs)
    if "packing_checked" not in st.session_state:
        st.session_state["packing_checked"] = {}

    st.markdown(
        """
        <div id="packing-checklist"></div>
        <div class="ww-section-header" style="margin-top: 1.75rem;">
            <div class="ww-section-eyebrow">Trip Readiness</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">Smart Packing Checklist</h3>
            <p class="ww-section-sub">
                Tailored to your destination, duration, and planned activities. Check off items as you pack.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    checked_count = sum(
        1 for item in items if st.session_state["packing_checked"].get(item, False)
    )
    total_count = len(items)
    if total_count > 0:
        st.progress(
            checked_count / total_count,
            text=f"Packed {checked_count} of {total_count} essential items",
        )

    col_left, col_right = st.columns(2, gap="medium")
    for idx, item in enumerate(items):
        target_col = col_left if idx % 2 == 0 else col_right
        with target_col:
            current_val = st.session_state["packing_checked"].get(item, False)
            updated_val = st.checkbox(
                item,
                value=current_val,
                key=f"packing_checkbox_{idx}",
            )
            st.session_state["packing_checked"][item] = updated_val


def render_travel_assistant(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> None:
    """Render the AI Travel Assistant chat section supporting Q&A and day modifications."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "pending_modification" not in st.session_state:
        st.session_state["pending_modification"] = None

    st.markdown(
        """
        <div id="travel-assistant"></div>
        <div class="ww-section-header" style="margin-top: 1.75rem;">
            <div class="ww-section-eyebrow">Interactive Refinement</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">AI Travel Assistant</h3>
            <p class="ww-section-sub">
                Ask questions about your trip or request changes to any day (e.g., "Make Day 2 more relaxed" or "Suggest budget dinner options for Day 1").
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["chat_history"]:
        msg_html_parts = []
        for msg in st.session_state["chat_history"]:
            is_user = msg.get("role") == "user"
            cls = "ww-chat-user" if is_user else "ww-chat-assistant"
            label = "You" if is_user else "WanderWise Assistant"
            content = html.escape(msg.get("content", ""))
            msg_html_parts.append(
                f'<div class="ww-chat-msg {cls}">'
                f'<div class="ww-chat-role">{label}</div>'
                f'<div>{content}</div>'
                f"</div>"
            )
        st.markdown(
            f'<div class="ww-chat-box">{"".join(msg_html_parts)}</div>',
            unsafe_allow_html=True,
        )

    pending = st.session_state.get("pending_modification")
    if pending:
        summary_text = html.escape(
            pending.get("modification_summary") or "Proposed itinerary update is ready."
        )
        st.markdown(
            f"""
            <div class="ww-budget-assessment">
                <strong>Proposed Itinerary Update:</strong> {summary_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
        mod_col1, mod_col2, _ = st.columns([1.2, 1.0, 2.8], gap="small")
        with mod_col1:
            if st.button("Apply Changes", key="apply_mod_btn", type="primary", use_container_width=True):
                try:
                    updated_itinerary = apply_itinerary_modification(
                        itinerary, pending, trip_inputs
                    )
                    st.session_state["itinerary"] = updated_itinerary.model_dump()
                    st.session_state["pending_modification"] = None
                    st.session_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": "Applied the modification and updated your itinerary and budget.",
                        }
                    )
                    st.rerun()
                except TravelPlannerError as exc:
                    st.error(str(exc))
        with mod_col2:
            if st.button("Discard", key="discard_mod_btn", use_container_width=True):
                st.session_state["pending_modification"] = None
                st.rerun()

    with st.form("assistant_chat_form", clear_on_submit=True):
        user_prompt = st.text_input(
            "Ask a question or request a day modification",
            key="assistant_prompt_input",
            placeholder="e.g., What should I wear for temple visits? or Make Day 2 afternoon more relaxed.",
        )
        ask_submitted = st.form_submit_button(
            "Ask Assistant",
            type="primary",
            use_container_width=False,
        )

    if ask_submitted:
        if not user_prompt.strip():
            st.warning("Please enter a question or modification request for the assistant.")
        else:
            with st.spinner("Thinking through your trip details..."):
                try:
                    reply = ask_travel_assistant(
                        user_message=user_prompt,
                        itinerary=itinerary,
                        trip_inputs=trip_inputs,
                        chat_history=st.session_state["chat_history"],
                    )
                    st.session_state["chat_history"].append(
                        {"role": "user", "content": user_prompt.strip()}
                    )
                    st.session_state["chat_history"].append(
                        {"role": "assistant", "content": reply.answer}
                    )
                    if reply.has_itinerary_modification and (
                        reply.updated_day is not None
                        or reply.updated_budget_breakdown is not None
                    ):
                        st.session_state["pending_modification"] = {
                            "modification_summary": reply.modification_summary,
                            "updated_day": (
                                reply.updated_day.model_dump()
                                if reply.updated_day is not None
                                else None
                            ),
                            "updated_budget_breakdown": (
                                reply.updated_budget_breakdown.model_dump()
                                if reply.updated_budget_breakdown is not None
                                else None
                            ),
                        }
                    st.rerun()
                except TravelPlannerError as exc:
                    st.error(str(exc))


def render_make_your_trip_happen(
    trip_inputs: dict[str, Any],
    attractions: list[str],
) -> None:
    """Render external search shortcut cards for Flights, Hotels, Activities, and Maps."""
    links = build_booking_links(trip_inputs, attractions=attractions)
    dep_city = html.escape(trip_inputs["departure_city"])
    dest = html.escape(trip_inputs["destination"])
    dep_date = html.escape(trip_inputs["departure_date"])
    ret_date = html.escape(trip_inputs["return_date"])
    travellers = int(trip_inputs["travellers"])

    st.markdown(
        f"""
        <div id="book-trip"></div>
        <div class="ww-section-header" style="margin-top: 1.9rem;">
            <div class="ww-section-eyebrow">External Search Shortcuts</div>
            <h3 class="ww-section-title" style="font-size: 1.55rem;">Make Your Trip Happen</h3>
            <p class="ww-section-sub">
                Ready to check live availability and prices? Open pre-filled search pages on trusted
                external travel providers in a new tab.
            </p>
        </div>
        <div class="ww-booking-grid">
            <div class="ww-booking-card">
                <div>
                    <div class="ww-booking-kicker">Air Travel</div>
                    <h4 class="ww-booking-title">Find Flights</h4>
                    <p class="ww-booking-desc">
                        Search flights from <strong>{dep_city}</strong> to <strong>{dest}</strong>
                        for {dep_date} &rarr; {ret_date}.
                    </p>
                </div>
                <a href="{html.escape(links['flights_url'])}" target="_blank" rel="noopener noreferrer" class="ww-booking-btn ww-booking-btn-accent">
                    Search Google Flights &#8599;
                </a>
            </div>
            <div class="ww-booking-card">
                <div>
                    <div class="ww-booking-kicker">Accommodation</div>
                    <h4 class="ww-booking-title">Find Hotels</h4>
                    <p class="ww-booking-desc">
                        Explore stays in <strong>{dest}</strong> for {travellers} adult(s) from
                        {dep_date} to {ret_date}.
                    </p>
                </div>
                <a href="{html.escape(links['hotels_url'])}" target="_blank" rel="noopener noreferrer" class="ww-booking-btn">
                    Search Booking.com &#8599;
                </a>
            </div>
            <div class="ww-booking-card">
                <div>
                    <div class="ww-booking-kicker">Tours &amp; Tickets</div>
                    <h4 class="ww-booking-title">Explore Activities</h4>
                    <p class="ww-booking-desc">
                        Discover guided tours, entry passes, and local experiences in <strong>{dest}</strong>.
                    </p>
                </div>
                <a href="{html.escape(links['activities_url'])}" target="_blank" rel="noopener noreferrer" class="ww-booking-btn">
                    Browse GetYourGuide &#8599;
                </a>
            </div>
            <div class="ww-booking-card">
                <div>
                    <div class="ww-booking-kicker">Navigation</div>
                    <h4 class="ww-booking-title">Explore on Maps</h4>
                    <p class="ww-booking-desc">
                        View <strong>{dest}</strong> neighbourhoods, distances, and landmarks on Google Maps.
                    </p>
                </div>
                <a href="{html.escape(links['maps_url'])}" target="_blank" rel="noopener noreferrer" class="ww-booking-btn">
                    Open Google Maps &#8599;
                </a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if links["attraction_links"]:
        chips_html = "".join(
            f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer" class="ww-map-chip">'
            f'{html.escape(name)} &#8599;</a>'
            for name, url in links["attraction_links"]
        )
        st.markdown(
            f"""
            <div class="ww-map-attractions">
                <div class="ww-map-attractions-title">Quick Map Links for Attractions in Your Itinerary</div>
                <div>{chips_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Booking shortcut disclaimer: Links above open external provider websites in a new tab "
        "where you can check live fares, availability, and complete any bookings directly. "
        "WanderWise does not process bookings or display live provider pricing."
    )


def render_itinerary_output(
    itinerary: TravelItinerary, trip_inputs: dict[str, Any]
) -> None:
    """Render the generated itinerary in a polished editorial layout."""
    safe_dep_city = html.escape(trip_inputs["departure_city"])
    safe_dest_title = html.escape(trip_inputs["destination"])
    safe_dep_date = html.escape(trip_inputs["departure_date"])
    safe_ret_date = html.escape(trip_inputs["return_date"])
    safe_intro = html.escape(itinerary.destination_intro)
    safe_style = html.escape(trip_inputs["travel_style"])
    safe_budget_pref = html.escape(trip_inputs["budget_preference"])
    interest_pills = "".join(
        f'<span class="ww-pill">{html.escape(item)}</span>'
        for item in trip_inputs["interests"]
    )

    nights = int(trip_inputs.get("nights", max(0, int(trip_inputs["days"]) - 1)))
    st.markdown(
        f"""
        <div class="ww-summary-card">
            <div class="ww-section-eyebrow">Your Personalized Trip</div>
            <h2 class="ww-summary-title">{safe_dep_city} &rarr; {safe_dest_title} ({trip_inputs['days']}-Day Plan)</h2>
            <div class="ww-meta-pills">
                <span class="ww-pill ww-pill-warm">{safe_dep_date} to {safe_ret_date}</span>
                <span class="ww-pill">{trip_inputs['days']} Day(s) / {nights} Night(s)</span>
                <span class="ww-pill">{trip_inputs['travellers']} Traveller(s)</span>
                <span class="ww-pill">{safe_style} Style</span>
                <span class="ww-pill">{safe_budget_pref}</span>
                {interest_pills}
            </div>
            <p class="ww-summary-intro">{safe_intro}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if trip_inputs.get("date_mismatch_note"):
        st.info(trip_inputs["date_mismatch_note"])

    st.markdown(
        """
        <div class="ww-notice-banner">
            <strong>AI Estimate Notice:</strong> Schedules and INR cost figures are AI-generated
            planning estimates. WanderWise does not display live hotel prices, live weather
            forecasts, or real-time booking availability.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action bar: Download & Generate Again
    safe_dest_slug = (
        re.sub(r"[^a-z0-9]+", "_", trip_inputs["destination"].lower()).strip("_")
        or "trip"
    )
    file_name = f"wanderwise_{safe_dest_slug}_{trip_inputs['days']}d_itinerary.txt"
    txt_content = format_itinerary_as_text(
        itinerary,
        trip_inputs,
        packing_checked=st.session_state.get("packing_checked"),
    )

    action_col1, action_col2, _ = st.columns([1.3, 1.1, 2.6], gap="small")
    with action_col1:
        st.download_button(
            label="Download Itinerary (.txt)",
            data=txt_content,
            file_name=file_name,
            mime="text/plain",
            use_container_width=True,
        )
    with action_col2:
        if st.button("Generate Again", key="regenerate_plan_btn", use_container_width=True):
            with st.spinner("Crafting a fresh itinerary variation for you..."):
                try:
                    sig = get_estimation_signature(trip_inputs)
                    stage_a_cache = st.session_state.setdefault("stage_a_cache", {})
                    stage_a_cache.pop(sig, None)
                    new_itinerary = generate_itinerary(trip_inputs, cost_cache=stage_a_cache)
                    st.session_state["itinerary"] = new_itinerary.model_dump()
                    st.session_state["chat_history"] = []
                    st.session_state["pending_modification"] = None
                    st.session_state["packing_checked"] = {}
                    st.rerun()
                except TravelPlannerError as exc:
                    st.error(str(exc))

    # Budget Breakdown
    render_budget_section(itinerary, trip_inputs)

    # Day-wise Schedule in Expanders
    st.markdown(
        """
        <div class="ww-section-header" style="margin-top: 1.75rem;">
            <div class="ww-section-eyebrow">Day-by-Day Plan</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">Your Daily Schedule</h3>
            <p class="ww-section-sub">
                Expand any day to explore morning, afternoon, and evening plans along with local dining picks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_attractions: list[str] = []
    if not itinerary.days:
        st.markdown(
            """
            <div class="ww-empty-itinerary">
                A full day-by-day itinerary was not fabricated because the entered budget is below the
                realistic minimum cost for this trip. Try increasing your budget or reducing the trip
                duration above and click <strong>Generate My Travel Plan</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    for day in itinerary.days:
        all_attractions.extend(day.recommended_attractions)
        expander_title = (
            f"Day {day.day_number}: {day.title}  •  Est. ₹{day.estimated_day_cost_inr:,}"
        )
        with st.expander(expander_title, expanded=(day.day_number == 1)):
            col_m, col_a, col_e = st.columns(3, gap="medium")
            with col_m:
                st.markdown(
                    f"""
                    <div class="ww-time-slot">
                        <div class="ww-time-label">Morning</div>
                        <p class="ww-time-text">{html.escape(day.morning)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_a:
                st.markdown(
                    f"""
                    <div class="ww-time-slot">
                        <div class="ww-time-label">Afternoon</div>
                        <p class="ww-time-text">{html.escape(day.afternoon)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_e:
                st.markdown(
                    f"""
                    <div class="ww-time-slot">
                        <div class="ww-time-label">Evening</div>
                        <p class="ww-time-text">{html.escape(day.evening)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            detail_col1, detail_col2 = st.columns(2, gap="medium")
            with detail_col1:
                attractions_tags = (
                    "".join(
                        f'<span class="ww-tag">{html.escape(attr)}</span>'
                        for attr in day.recommended_attractions
                    )
                    if day.recommended_attractions
                    else '<span class="ww-tag">Flexible local exploration</span>'
                )
                st.markdown(
                    f"""
                    <div class="ww-detail-box">
                        <div class="ww-detail-title">Recommended Attractions &amp; Experiences</div>
                        <div class="ww-tag-list">{attractions_tags}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with detail_col2:
                food_tags = (
                    "".join(
                        f'<span class="ww-tag">{html.escape(dish)}</span>'
                        for dish in day.suggested_local_food
                    )
                    if day.suggested_local_food
                    else '<span class="ww-tag">Local café and street food</span>'
                )
                st.markdown(
                    f"""
                    <div class="ww-detail-box">
                        <div class="ww-detail-title">Food Recommendations</div>
                        <div class="ww-tag-list">{food_tags}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption(
                f"Estimated Expense for Day {day.day_number}: ₹{day.estimated_day_cost_inr:,} "
                "(AI-generated estimate)"
            )

    # Accommodation & Transportation Recommendations
    rec_col1, rec_col2 = st.columns(2, gap="medium")
    with rec_col1:
        st.markdown(
            """
            <div class="ww-section-header" style="margin-top: 1.5rem;">
                <div class="ww-section-eyebrow">Where to Stay</div>
                <h3 class="ww-section-title" style="font-size: 1.35rem;">Accommodation Suggestions</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        accomm_items = itinerary.accommodation_suggestions or [
            f"Look for centrally located stays in {trip_inputs['destination']} aligned with your {trip_inputs['budget_preference']} preference."
        ]
        for item in accomm_items:
            st.markdown(
                f'<div class="ww-info-card">{html.escape(item)}</div>',
                unsafe_allow_html=True,
            )

    with rec_col2:
        st.markdown(
            """
            <div class="ww-section-header" style="margin-top: 1.5rem;">
                <div class="ww-section-eyebrow">Getting Around</div>
                <h3 class="ww-section-title" style="font-size: 1.35rem;">Transportation Recommendations</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        transport_items = itinerary.transportation_recommendations or [
            f"Compare direct flights or rail routes from {trip_inputs['departure_city']} to {trip_inputs['destination']} and use local transit passes where available."
        ]
        for item in transport_items:
            st.markdown(
                f'<div class="ww-info-card">{html.escape(item)}</div>',
                unsafe_allow_html=True,
            )

    # Practical Travel Tips
    st.markdown(
        """
        <div class="ww-section-header" style="margin-top: 1.5rem;">
            <div class="ww-section-eyebrow">Good to Know</div>
            <h3 class="ww-section-title" style="font-size: 1.45rem;">Practical Travel Tips</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tips = itinerary.practical_tips or [
        "Keep digital and physical copies of essential travel documents handy."
    ]
    tip_cols = st.columns(2, gap="medium")
    for idx, tip in enumerate(tips):
        with tip_cols[idx % 2]:
            st.markdown(
                f'<div class="ww-info-card">{html.escape(tip)}</div>',
                unsafe_allow_html=True,
            )

    # Interactive Destination Map
    render_interactive_map(itinerary, trip_inputs)

    # Smart Packing Checklist
    render_packing_checklist(itinerary, trip_inputs)

    # AI Travel Assistant (Q&A and Day Modifications)
    render_travel_assistant(itinerary, trip_inputs)

    # Make Your Trip Happen (External Search Shortcuts)
    render_make_your_trip_happen(trip_inputs, attractions=all_attractions)


def render_about_and_footer() -> None:
    """Render the About WanderWise overview and footer."""
    st.markdown(
        """
        <div id="about"></div>
        <div class="ww-section-header" style="margin-top: 2.2rem;">
            <div class="ww-section-eyebrow">How It Works</div>
            <h2 class="ww-section-title">About WanderWise</h2>
            <p class="ww-section-sub">
                Thoughtful itinerary planning designed to turn travel ideas into structured day-by-day plans.
            </p>
        </div>
        <div class="ww-about-grid">
            <div class="ww-about-card">
                <div class="ww-about-step">01 &bull; Share Your Vision</div>
                <h4>Set Route, Dates &amp; Budget</h4>
                <p>Enter your departure city, destination, travel dates, group size, and preferred budget strategy in INR.</p>
            </div>
            <div class="ww-about-card">
                <div class="ww-about-step">02 &bull; Intelligent Curation</div>
                <h4>Structured AI Itinerary</h4>
                <p>WanderWise crafts morning, afternoon, and evening schedules paired with stay suggestions, transit advice, and local food picks.</p>
            </div>
            <div class="ww-about-card">
                <div class="ww-about-step">03 &bull; Take It Anywhere</div>
                <h4>Search, Refine &amp; Export</h4>
                <p>Launch flight, hotel, activity, and map searches in a new tab, regenerate fresh plans anytime, or download as a text file.</p>
            </div>
        </div>
        <footer class="ww-footer">
            <div>
                <div class="ww-footer-brand">WanderWise &mdash; Explore more. Plan smarter.</div>
                <div>AI-powered personalized travel planning built with Streamlit and Google Gemini.</div>
            </div>
            <div class="ww-footer-disclaimer">
                Disclaimer: All itineraries, schedules, and INR expenses generated by WanderWise are
                AI-generated estimates for planning purposes only and do not reflect live hotel prices,
                real-time weather forecasts, or booking availability.
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Configure page, render homepage & planner, and manage session state."""
    st.set_page_config(
        page_title="WanderWise – Your AI Travel Planner",
        page_icon="🧭",
        layout="wide",
    )

    # Initialize session state keys before rendering widgets
    if "itinerary" not in st.session_state:
        st.session_state["itinerary"] = None
    if "trip_inputs" not in st.session_state:
        st.session_state["trip_inputs"] = None
    if "destination_input" not in st.session_state:
        st.session_state["destination_input"] = ""
    if "departure_city_input" not in st.session_state:
        st.session_state["departure_city_input"] = ""
    if "selected_destination_notice" not in st.session_state:
        st.session_state["selected_destination_notice"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "pending_modification" not in st.session_state:
        st.session_state["pending_modification"] = None
    if "packing_checked" not in st.session_state:
        st.session_state["packing_checked"] = {}
    if "stage_a_cache" not in st.session_state:
        st.session_state["stage_a_cache"] = {}

    inject_custom_css()
    render_navbar()
    render_hero()
    render_popular_destinations()

    # Trip Planner Section
    st.markdown(
        """
        <div id="plan-trip"></div>
        <div class="ww-section-header" style="margin-top: 2.25rem;">
            <div class="ww-section-eyebrow">Tailored For You</div>
            <h2 class="ww-section-title">Design your perfect getaway</h2>
            <p class="ww-section-sub">
                Tell us where you are departing from, your travel dates, and how you want to manage your budget.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["selected_destination_notice"]:
        chosen = st.session_state["selected_destination_notice"]
        st.success(
            f"{chosen} has been added to your trip planner below. Customize your details and generate your plan."
        )
        st.session_state["selected_destination_notice"] = None

    default_departure_date = date.today() + timedelta(days=14)
    default_return_date = default_departure_date + timedelta(days=4)

    with st.form("travel_planner_form"):
        st.markdown(
            '<div class="ww-form-group-label">Destination and trip details</div>',
            unsafe_allow_html=True,
        )

        route_col1, route_col2 = st.columns(2, gap="medium")
        with route_col1:
            departure_city = st.text_input(
                "Departure city",
                key="departure_city_input",
                placeholder="Where are you travelling from? e.g., Delhi, Mumbai, Bengaluru",
                help="Used to tailor transport recommendations and flight search links.",
            )
        with route_col2:
            destination = st.text_input(
                "Destination",
                key="destination_input",
                placeholder="Where would you like to go? e.g., Jaipur, Bali, Switzerland, Paris",
                help="Enter a city, region, or country—or pick a destination card above.",
            )

        date_col1, date_col2, date_col3 = st.columns(3, gap="medium")
        with date_col1:
            departure_date = st.date_input(
                "Departure date",
                value=default_departure_date,
                help="Select your outbound travel date.",
            )
        with date_col2:
            return_date = st.date_input(
                "Return date",
                value=default_return_date,
                help="Select your return travel date (must be after departure date).",
            )
        with date_col3:
            days = st.slider(
                "Number of days",
                min_value=MIN_DAYS,
                max_value=MAX_DAYS,
                value=4,
                help="Select how many days of detailed itinerary you want (1–15 days).",
            )

        group_col1, group_col2 = st.columns(2, gap="medium")
        with group_col1:
            travellers = st.number_input(
                "Number of travellers",
                min_value=1,
                max_value=20,
                value=2,
                step=1,
                help="Total number of people travelling together.",
            )
        with group_col2:
            budget_inr = st.number_input(
                "Total budget (INR)",
                min_value=500,
                max_value=1_000_000_000,
                value=30000,
                step=1000,
                help="Maximum total spending limit for the whole group in Indian Rupees (₹).",
            )

        st.markdown(
            '<div class="ww-form-group-label" style="margin-top: 1.25rem;">Your travel preferences</div>',
            unsafe_allow_html=True,
        )

        budget_preference = st.radio(
            "How would you like to manage your budget?",
            options=list(BUDGET_PREFERENCES.keys()),
            index=list(BUDGET_PREFERENCES.keys()).index(DEFAULT_BUDGET_PREFERENCE),
            horizontal=True,
            help="Sets your accommodation, dining, and transport quality tier for cost estimation, then compares against your entered budget.",
        )

        st.markdown(
            """
            <div class="ww-budget-helper">
                <strong>Budget Saver:</strong> Economical stays, local food &amp; transit &nbsp;&bull;&nbsp;
                <strong>Balanced Experience:</strong> Comfortable mid-range quality &nbsp;&bull;&nbsp;
                <strong>Premium / Use My Budget:</strong> Upscale stays, private transport &amp; curated experiences
            </div>
            """,
            unsafe_allow_html=True,
        )

        pref_col1, pref_col2 = st.columns([1, 1.5], gap="medium")
        with pref_col1:
            travel_style = st.radio(
                "Travel style",
                options=list(TRAVEL_STYLES),
                index=1,
                horizontal=True,
            )
        with pref_col2:
            interests = st.multiselect(
                "Interests",
                options=list(INTEREST_OPTIONS),
                default=["Sightseeing", "Food"],
                help="Select one or more travel interests to shape your itinerary.",
            )

        preferences = st.text_area(
            "Additional preferences (optional)",
            placeholder="e.g., Vegetarian dining, relaxed mornings, family-friendly stops, scenic cafes...",
            max_chars=500,
            height=90,
        )

        submitted = st.form_submit_button(
            "Generate My Travel Plan",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        cleaned_inputs, validation_errors = validate_inputs(
            departure_city=departure_city,
            destination=destination,
            departure_date=departure_date if isinstance(departure_date, date) else None,
            return_date=return_date if isinstance(return_date, date) else None,
            days=int(days),
            travellers=int(travellers),
            budget_inr=int(budget_inr),
            travel_style=travel_style,
            budget_preference=budget_preference,
            interests=interests,
            preferences=preferences,
        )

        if validation_errors:
            for err in validation_errors:
                st.warning(err)
        elif cleaned_inputs is not None:
            with st.spinner(
                f"Estimating trip costs & designing your {cleaned_inputs['days']}-day getaway from "
                f"{cleaned_inputs['departure_city']} to {cleaned_inputs['destination']}..."
            ):
                try:
                    itinerary = generate_itinerary(
                        cleaned_inputs,
                        cost_cache=st.session_state["stage_a_cache"],
                    )
                    st.session_state["itinerary"] = itinerary.model_dump()
                    st.session_state["trip_inputs"] = cleaned_inputs
                    st.session_state["chat_history"] = []
                    st.session_state["pending_modification"] = None
                    st.session_state["packing_checked"] = {}
                except TravelPlannerError as exc:
                    st.error(str(exc))

    # Generated Itinerary Section
    st.markdown('<div id="my-itinerary"></div>', unsafe_allow_html=True)
    if st.session_state["itinerary"] and st.session_state["trip_inputs"]:
        stored_itinerary = TravelItinerary.model_validate(st.session_state["itinerary"])
        render_itinerary_output(stored_itinerary, st.session_state["trip_inputs"])
    else:
        st.markdown(
            """
            <div class="ww-empty-itinerary">
                Your personalized itinerary, INR budget breakdown, and booking search links will appear here once generated.
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_about_and_footer()


if __name__ == "__main__":
    main()
