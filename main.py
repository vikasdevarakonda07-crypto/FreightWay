"""FreightWay — Autonomous Return-Load (Backhaul) & Margin-Protection Agent."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from groq import Groq
from pydantic import BaseModel, Field
from sie_sdk import SIEClient

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("freightway")

BASE_DIR = Path(__file__).resolve().parent
SIE_API_KEY = os.getenv("SIE_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GLM_OCR_MODEL = "zai-org/GLM-OCR"
GLINER_MODEL = "urchade/gliner_multi-v2.1"
EXTRACT_MODEL = GLINER_MODEL
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_FALLBACK_MODEL = "BAAI/bge-m3"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
BROKER_MEMORY_FILE = BASE_DIR / "broker_memory.json"
NO_ENTRY_HUBS: set[str] = {"pune", "hyderabad", "mumbai", "bengaluru", "chennai", "delhi"}
ALLOWED_VOICE_EXTENSIONS: set[str] = {".ogg", ".mp3", ".wav", ".m4a", ".webm"}

GLINER_LABELS = [
    "origin city",
    "destination city",
    "freight rate",
    "truck type",
    "broker or transport company",
    "deadhead distance",
    "payment terms",
]

CITY_ALIASES: dict[str, str] = {
    "bengaluru": "bengaluru",
    "bangalore": "bengaluru",
    "blr": "bengaluru",
    "peenya": "bengaluru",
    "electronic city": "bengaluru",
    "hyd": "hyderabad",
    "hyderabad": "hyderabad",
    "patancheru": "hyderabad",
    "jeedimetla": "hyderabad",
    "autonagar": "hyderabad",
    "balanagar": "hyderabad",
    "medchal": "hyderabad",
    "wadi": "wadi",
    "wadi jn": "wadi",
    "kalburgi": "wadi",
    "kalaburagi": "wadi",
    "gulbarga": "wadi",
    "shahabad": "wadi",
    "pune": "pune",
    "poona": "pune",
    "chakan": "pune",
    "pimpri": "pune",
    "bhosari": "pune",
    "ranjangaon": "pune",
    "mumbai": "mumbai",
    "bom": "mumbai",
    "bhiwandi": "mumbai",
    "navi mumbai": "mumbai",
    "solapur": "solapur",
    "sholapur": "solapur",
    "akkalkot": "solapur",
    "pandharpur": "solapur",
    "chennai": "chennai",
    "vijayawada": "vijayawada",
    "nagpur": "nagpur",
    "nashik": "nashik",
    "hubli": "hubballi",
    "hubballi": "hubballi",
    "belgaum": "belagavi",
    "belagavi": "belagavi",
    "zaheerabad": "zaheerabad",
    "zahirabad": "zaheerabad",
    "humnabad": "humnabad",
    "omerga": "omerga",
    "umarga": "omerga",
    "indapur": "indapur",
    "bidar": "bidar",
    "vijayapura": "vijayapura",
    "bijapur": "vijayapura",
    "delhi": "delhi",
    "ahmedabad": "ahmedabad",
}

CANONICAL_CITY_DISPLAY: dict[str, str] = {
    "hyderabad": "Hyderabad",
    "wadi": "Wadi",
    "pune": "Pune",
    "solapur": "Solapur",
    "mumbai": "Mumbai",
    "bengaluru": "Bengaluru",
    "chennai": "Chennai",
    "vijayawada": "Vijayawada",
    "nagpur": "Nagpur",
    "nashik": "Nashik",
    "hubballi": "Hubballi",
    "belagavi": "Belagavi",
    "zaheerabad": "Zaheerabad",
    "humnabad": "Humnabad",
    "omerga": "Omerga",
    "indapur": "Indapur",
    "bidar": "Bidar",
    "vijayapura": "Vijayapura",
    "delhi": "Delhi",
    "ahmedabad": "Ahmedabad",
}

ROUTE_NOISE_WORDS: set[str] = {
    "loading", "unloading", "load", "unload", "side", "gate", "plant",
    "bypass", "circle", "crossing", "point", "area", "hub", "park",
    "midc", "siding", "road", "rd", "near", "opp", "factory", "godown",
    "warehouse", "from", "to", "at", "in", "ki", "ka", "ke", "se",
    "me", "mein", "urgent", "ready", "truck", "open", "container",
    "bhaada", "bhada", "rate", "fixed", "today", "tomorrow", "jn", "junction",
}

DEFAULT_FALLBACK_DISTANCE_KM = 250
DEFAULT_FALLBACK_TOLL_INR = 1000

CORRIDOR_ROUTES: dict[tuple[str, str], dict[str, int]] = {
    ("pune", "hyderabad"): {"distance_km": 560, "toll_inr": 1850},
    ("pune", "wadi"): {"distance_km": 390, "toll_inr": 1450},
    ("pune", "solapur"): {"distance_km": 250, "toll_inr": 950},
    ("pune", "zaheerabad"): {"distance_km": 445, "toll_inr": 1650},
    ("pune", "humnabad"): {"distance_km": 395, "toll_inr": 1450},
    ("pune", "omerga"): {"distance_km": 340, "toll_inr": 1250},
    ("pune", "indapur"): {"distance_km": 135, "toll_inr": 480},
    ("pune", "bengaluru"): {"distance_km": 840, "toll_inr": 3100},
    ("pune", "mumbai"): {"distance_km": 150, "toll_inr": 650},
    ("pune", "nagpur"): {"distance_km": 710, "toll_inr": 2700},
    ("pune", "chennai"): {"distance_km": 1180, "toll_inr": 4200},
    ("pune", "vijayawada"): {"distance_km": 820, "toll_inr": 3000},
    ("pune", "delhi"): {"distance_km": 1420, "toll_inr": 5100},
    ("pune", "hubballi"): {"distance_km": 420, "toll_inr": 1550},
    ("pune", "kolhapur"): {"distance_km": 230, "toll_inr": 850},
    ("pune", "belagavi"): {"distance_km": 340, "toll_inr": 1250},
    ("mumbai", "ahmedabad"): {"distance_km": 530, "toll_inr": 2100},
    ("mumbai", "hyderabad"): {"distance_km": 710, "toll_inr": 2400},
    ("mumbai", "bengaluru"): {"distance_km": 980, "toll_inr": 3600},
    ("mumbai", "wadi"): {"distance_km": 540, "toll_inr": 1950},
    ("nashik", "hyderabad"): {"distance_km": 690, "toll_inr": 2600},
    ("hyderabad", "bengaluru"): {"distance_km": 570, "toll_inr": 2200},
    ("hyderabad", "chennai"): {"distance_km": 630, "toll_inr": 2400},
    ("hyderabad", "vijayawada"): {"distance_km": 275, "toll_inr": 950},
    ("hyderabad", "wadi"): {"distance_km": 190, "toll_inr": 450},
    ("hyderabad", "solapur"): {"distance_km": 310, "toll_inr": 1150},
    ("hyderabad", "zaheerabad"): {"distance_km": 115, "toll_inr": 380},
    ("hyderabad", "humnabad"): {"distance_km": 175, "toll_inr": 600},
    ("hyderabad", "omerga"): {"distance_km": 225, "toll_inr": 800},
    ("hyderabad", "bidar"): {"distance_km": 145, "toll_inr": 450},
    ("solapur", "wadi"): {"distance_km": 150, "toll_inr": 520},
    ("solapur", "zaheerabad"): {"distance_km": 200, "toll_inr": 720},
    ("wadi", "zaheerabad"): {"distance_km": 130, "toll_inr": 420},
    ("wadi", "bengaluru"): {"distance_km": 520, "toll_inr": 1900},
    ("wadi", "chennai"): {"distance_km": 690, "toll_inr": 2500},
}

VERIFIED_DIESEL_RATES_BY_CITY: dict[str, tuple[float, str]] = {
    "vijayawada": (104.96, "Andhra Pradesh"),
    "hyderabad": (104.23, "Telangana"),
    "zaheerabad": (104.23, "Telangana"),
    "wadi": (99.36, "Karnataka"),
    "bengaluru": (99.36, "Karnataka"),
    "hubballi": (99.36, "Karnataka"),
    "belagavi": (99.36, "Karnataka"),
    "bidar": (99.36, "Karnataka"),
    "humnabad": (99.36, "Karnataka"),
    "pune": (98.55, "Maharashtra"),
    "solapur": (98.55, "Maharashtra"),
    "kolhapur": (98.55, "Maharashtra"),
    "nashik": (98.55, "Maharashtra"),
    "aurangabad": (98.55, "Maharashtra"),
    "nagpur": (98.55, "Maharashtra"),
    "omerga": (98.55, "Maharashtra"),
    "indapur": (98.55, "Maharashtra"),
    "mumbai": (97.83, "Maharashtra"),
    "chennai": (100.75, "Tamil Nadu"),
    "delhi": (87.62, "Delhi"),
    "ahmedabad": (92.17, "Gujarat"),
    "surat": (92.11, "Gujarat"),
    "kolkata": (91.76, "West Bengal"),
}

VERIFIED_2AXLE_TOLLS: dict[tuple[str, str], int] = {
    ("hyderabad", "mumbai"): 2400,
    ("hyderabad", "pune"): 1850,
    ("hyderabad", "vijayawada"): 950,
    ("wadi", "hyderabad"): 450,
    ("mumbai", "wadi"): 1950,
}

AXLE_TOLL_RATES_PER_KM: dict[str, float] = {
    "LCV": 1.8,
    "2-Axle": 3.4,
    "3-Axle": 4.2,
}

DIESEL_PRICE_CACHE: dict[str, dict[str, Any]] = {}

CORRIDOR_DISTANCES_KM: dict[tuple[str, str], int] = {
    pair: meta["distance_km"] for pair, meta in CORRIDOR_ROUTES.items()
}
CORRIDOR_TOLLS_INR: dict[tuple[str, str], int] = {
    pair: meta["toll_inr"] for pair, meta in CORRIDOR_ROUTES.items()
}

INITIAL_LOADS: list[dict[str, Any]] = [
    {
        "id": "L1",
        "broker_name": "Sharma Transport",
        "origin": "Pune (Chakan)",
        "destination": "Hyderabad (Jeedimetla)",
        "truck_type": "16T Open",
        "gross_rate_inr": 29500,
        "distance_km": 560,
        "deadhead_km": 18,
        "payment_days": 2,
        "payment_terms": "2-day cash / UPI",
        "phone": "+919822011223",
        "raw_text": (
            "Urgent return load Chakan Pune to Hyderabad Jeedimetla 16T Open body. "
            "Bhaada Rs 29,500/- fixed. Loading 18km from Talegaon. "
            "80% cash on loading, balance 2 days me UPI. Call Sharma Transport"
        ),
        "raw_whatsapp": (
            "Urgent return load Chakan Pune to Hyderabad Jeedimetla 16T Open body. "
            "Bhaada Rs 29,500/- fixed. Loading 18km from Talegaon. "
            "80% cash on loading, balance 2 days me UPI. Call Sharma Transport"
        ),
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "L2",
        "broker_name": "Raju Logistics",
        "origin": "Pune (Baramati MIDC)",
        "destination": "Hyderabad (Patancheru)",
        "truck_type": "16T Open",
        "gross_rate_inr": 31500,
        "distance_km": 560,
        "deadhead_km": 75,
        "payment_days": 38,
        "payment_terms": "38-day credit",
        "phone": "+919823044556",
        "raw_text": (
            "Pune Baramati side se Hyderabad Patancheru 16T Open chahiye. "
            "Bhaada 31,500 milega! Khali gaadi 75km bhejna padega pickup ke liye. "
            "Payment 38 days credit after original LR. Raju Logistics"
        ),
        "raw_whatsapp": (
            "Pune Baramati side se Hyderabad Patancheru 16T Open chahiye. "
            "Bhaada 31,500 milega! Khali gaadi 75km bhejna padega pickup ke liye. "
            "Payment 38 days credit after original LR. Raju Logistics"
        ),
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "L3",
        "broker_name": "Deccan Freight",
        "origin": "Pune (Bhosari)",
        "destination": "Hyderabad (Balanagar)",
        "truck_type": "16T Open",
        "gross_rate_inr": 25500,
        "distance_km": 560,
        "deadhead_km": 12,
        "payment_days": 7,
        "payment_terms": "7-day credit",
        "phone": "+919890077889",
        "raw_text": (
            "Bhosari Pune to Hyderabad Balanagar 16T Open return load ready. "
            "Rate 25,500/-, pickup sirf 12km door hai. "
            "Payment 7 din me account me. Deccan Freight"
        ),
        "raw_whatsapp": (
            "Bhosari Pune to Hyderabad Balanagar 16T Open return load ready. "
            "Rate 25,500/-, pickup sirf 12km door hai. "
            "Payment 7 din me account me. Deccan Freight"
        ),
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "S1",
        "broker_name": "Siddheshwar Carriers",
        "origin": "Solapur (MIDC Chincholi)",
        "destination": "Hyderabad (Jeedimetla)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 19200,
        "distance_km": 310,
        "deadhead_km": 10,
        "payment_days": 2,
        "payment_terms": "2-day cash / UPI",
        "phone": "+919822055441",
        "raw_text": "Solapur Chincholi MIDC se Hyderabad Jeedimetla 10-Tyre ready. Bhaada Rs 19,200/-, pickup 10km, 2 days UPI cash. Siddheshwar Carriers",
        "raw_whatsapp": "Solapur Chincholi MIDC se Hyderabad Jeedimetla 10-Tyre ready. Bhaada Rs 19,200/-, pickup 10km, 2 days UPI cash. Siddheshwar Carriers",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "S2",
        "broker_name": "Deccan Sugar Logistics",
        "origin": "Solapur (Akkalkot Rd)",
        "destination": "Hyderabad (Balanagar)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 16200,
        "distance_km": 310,
        "deadhead_km": 14,
        "payment_days": 7,
        "payment_terms": "7-day credit",
        "phone": "+919823099881",
        "raw_text": "Solapur to Hyderabad Balanagar 10-Tyre sugar load. Rate 16,200/-, pickup 14km, payment 7 days bank transfer. Deccan Sugar Logistics",
        "raw_whatsapp": "Solapur to Hyderabad Balanagar 10-Tyre sugar load. Rate 16,200/-, pickup 14km, payment 7 days bank transfer. Deccan Sugar Logistics",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "S3",
        "broker_name": "Pandharpur Freight",
        "origin": "Solapur (Pandharpur)",
        "destination": "Hyderabad (Patancheru)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 21500,
        "distance_km": 310,
        "deadhead_km": 68,
        "payment_days": 35,
        "payment_terms": "35-day credit",
        "phone": "+919890011229",
        "raw_text": "Pandharpur Solapur se Hyderabad 10-Tyre bhaada 21,500/- milega! Khali pickup 68km door aur 35 days credit. Pandharpur Freight",
        "raw_whatsapp": "Pandharpur Solapur se Hyderabad 10-Tyre bhaada 21,500/- milega! Khali pickup 68km door aur 35 days credit. Pandharpur Freight",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "B1",
        "broker_name": "Nandi Roadlines",
        "origin": "Bengaluru (Peenya)",
        "destination": "Hyderabad (Shamshabad)",
        "truck_type": "20ft Container",
        "gross_rate_inr": 29800,
        "distance_km": 570,
        "deadhead_km": 12,
        "payment_days": 2,
        "payment_terms": "2-day UPI cash",
        "phone": "+919845022334",
        "raw_text": "ಬೆಂಗಳೂರು ಪೀಣ್ಯದಿಂದ ಹೈದರಾಬಾದ್ 20ft Container ಲೋಡ್ ಇದೆ. ಬಾಡಿಗೆ ₹29,800/-, 12km ಪಿಕಪ್, 2 ದಿನದಲ್ಲಿ UPI. ನಂದಿ ರೋಡ್‌ಲೈನ್ಸ್",
        "raw_whatsapp": "ಬೆಂಗಳೂರು ಪೀಣ್ಯದಿಂದ ಹೈದರಾಬಾದ್ 20ft Container ಲೋಡ್ ಇದೆ. ಬಾಡಿಗೆ ₹29,800/-, 12km ಪಿಕಪ್, 2 ದಿನದಲ್ಲಿ UPI. ನಂದಿ ರೋಡ್‌ಲೈನ್ಸ್",
        "normalized_text": "Bengaluru Peenya to Hyderabad Shamshabad 20ft Container load available. Freight Rs 29,800/-, 12km pickup, 2 days UPI cash. Nandi Roadlines",
        "detected_language": "Kannada",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "B2",
        "broker_name": "Silk City Movers",
        "origin": "Bengaluru (Nelamangala)",
        "destination": "Hyderabad (Kukatpally)",
        "truck_type": "20ft Container",
        "gross_rate_inr": 24900,
        "distance_km": 570,
        "deadhead_km": 16,
        "payment_days": 10,
        "payment_terms": "10-day credit",
        "phone": "+919845066778",
        "raw_text": "Bengaluru Nelamangala to Hyderabad 20ft Container return load. Rate Rs 24,900/-, 16km pickup, 10 days payment. Silk City Movers",
        "raw_whatsapp": "Bengaluru Nelamangala to Hyderabad 20ft Container return load. Rate Rs 24,900/-, 16km pickup, 10 days payment. Silk City Movers",
        "normalized_text": "",
        "detected_language": "English",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "B3",
        "broker_name": "Hosur Highway Cargo",
        "origin": "Bengaluru (Hosur Rd)",
        "destination": "Hyderabad (Patancheru)",
        "truck_type": "20ft Container",
        "gross_rate_inr": 32500,
        "distance_km": 570,
        "deadhead_km": 72,
        "payment_days": 36,
        "payment_terms": "36-day credit",
        "phone": "+919880033445",
        "raw_text": "Bengaluru Hosur border se Hyderabad 20ft Container Rs 32,500/-! Deadhead 72km empty run, 36 days credit after POD. Hosur Highway Cargo",
        "raw_whatsapp": "Bengaluru Hosur border se Hyderabad 20ft Container Rs 32,500/-! Deadhead 72km empty run, 36 days credit after POD. Hosur Highway Cargo",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "W1",
        "broker_name": "Gulbarga Cement Carriers",
        "origin": "Wadi (ACC Siding)",
        "destination": "Hyderabad (Sanathnagar)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 14500,
        "distance_km": 190,
        "deadhead_km": 8,
        "payment_days": 2,
        "payment_terms": "2-day cash / UPI",
        "phone": "+919845112233",
        "raw_text": "ವಾಡಿ ಎಸಿಸಿ ಸೈಡಿಂಗ್‌ನಿಂದ ಹೈದರಾಬಾದ್ 10-Tyre ಸಿಮೆಂಟ್ ಲೋಡ್ ರೆಡಿ ಇದೆ. ಬಾಡಿಗೆ ₹14,500/-, 8km ಪಿಕಪ್, 2 ದಿನದಲ್ಲಿ UPI. ಗುಲ್ಬರ್ಗಾ ಸಿಮೆಂಟ್ ಕ್ಯಾರಿಯರ್ಸ್",
        "raw_whatsapp": "ವಾಡಿ ಎಸಿಸಿ ಸೈಡಿಂಗ್‌ನಿಂದ ಹೈದರಾಬಾದ್ 10-Tyre ಸಿಮೆಂಟ್ ಲೋಡ್ ರೆಡಿ ಇದೆ. ಬಾಡಿಗೆ ₹14,500/-, 8km ಪಿಕಪ್, 2 ದಿನದಲ್ಲಿ UPI. ಗುಲ್ಬರ್ಗಾ ಸಿಮೆಂಟ್ ಕ್ಯಾರಿಯರ್ಸ್",
        "normalized_text": "Wadi ACC Siding to Hyderabad Sanathnagar 10-Tyre cement load ready. Freight Rs 14,500/-, 8km pickup, 2 days UPI. Gulbarga Cement Carriers",
        "detected_language": "Kannada",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "W2",
        "broker_name": "Shahabad Stone Freight",
        "origin": "Wadi (Shahabad)",
        "destination": "Hyderabad (Kukatpally)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 11400,
        "distance_km": 190,
        "deadhead_km": 14,
        "payment_days": 8,
        "payment_terms": "8-day credit",
        "phone": "+919845445566",
        "raw_text": "Wadi Shahabad se Hyderabad 10-Tyre return load. Rate Rs 11,400/-, 14km pickup, 8 days pay. Shahabad Stone Freight",
        "raw_whatsapp": "Wadi Shahabad se Hyderabad 10-Tyre return load. Rate Rs 11,400/-, 14km pickup, 8 days pay. Shahabad Stone Freight",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
    {
        "id": "W3",
        "broker_name": "Tandur Quarry Logistics",
        "origin": "Wadi (Tandur Bypass)",
        "destination": "Hyderabad (Patancheru)",
        "truck_type": "10-Tyre",
        "gross_rate_inr": 15200,
        "distance_km": 190,
        "deadhead_km": 68,
        "payment_days": 34,
        "payment_terms": "34-day credit",
        "phone": "+919845778899",
        "raw_text": "Wadi to Hyderabad 10-Tyre Rs 15,200/-! 68km khali deadhead, 34 days credit after POD. Tandur Quarry Logistics",
        "raw_whatsapp": "Wadi to Hyderabad 10-Tyre Rs 15,200/-! 68km khali deadhead, 34 days credit after POD. Tandur Quarry Logistics",
        "normalized_text": "",
        "detected_language": "Hinglish",
        "source": "WhatsApp Feed",
        "booked": False,
        "entities": [],
    },
]

LOADS: list[dict[str, Any]] = copy.deepcopy(INITIAL_LOADS)

INITIAL_BROKER_MEMORY: dict[str, dict[str, Any]] = {
    "sharma transport": {"broker_name": "Sharma Transport", "tag": "Fast Pay", "avg_pay_days": 2, "note": "UPI / cash within 48h", "trust_status": "trusted", "trips": 4},
    "raju logistics": {"broker_name": "Raju Logistics", "tag": "Avoid", "avg_pay_days": 38, "note": "Frequent 35+ day delays", "trust_status": "risky", "trips": 3},
    "deccan freight": {"broker_name": "Deccan Freight", "tag": "Delayed", "avg_pay_days": 7, "note": "Bank transfer in ~7 days", "trust_status": "neutral", "trips": 2},
    "siddheshwar carriers": {"broker_name": "Siddheshwar Carriers", "tag": "Fast Pay", "avg_pay_days": 2, "note": "Verified on-time cash/UPI", "trust_status": "trusted", "trips": 5},
    "pandharpur freight": {"broker_name": "Pandharpur Freight", "tag": "Avoid", "avg_pay_days": 35, "note": "Heavy POD credit delay", "trust_status": "risky", "trips": 2},
    "nandi roadlines": {"broker_name": "Nandi Roadlines", "tag": "Fast Pay", "avg_pay_days": 2, "note": "Consistent prompt UPI", "trust_status": "trusted", "trips": 6},
    "hosur highway cargo": {"broker_name": "Hosur Highway Cargo", "tag": "Avoid", "avg_pay_days": 36, "note": "Late balance settlement", "trust_status": "risky", "trips": 3},
    "gulbarga cement carriers": {"broker_name": "Gulbarga Cement Carriers", "tag": "Fast Pay", "avg_pay_days": 2, "note": "Same/next-day UPI", "trust_status": "trusted", "trips": 5},
    "tandur quarry logistics": {"broker_name": "Tandur Quarry Logistics", "tag": "Avoid", "avg_pay_days": 34, "note": "30+ day POD settlement", "trust_status": "risky", "trips": 2},
}


def _normalize_broker_key(broker_name: str) -> str:
    return re.sub(r"\s+", " ", (broker_name or "").strip().lower())


def _tag_to_trust_status(tag: str) -> str:
    if tag == "Fast Pay":
        return "trusted"
    if tag == "Avoid":
        return "risky"
    return "neutral"


def _load_broker_memory_from_disk() -> dict[str, dict[str, Any]]:
    """Load persisted broker ratings from broker_memory.json merged over initial defaults."""
    merged = copy.deepcopy(INITIAL_BROKER_MEMORY)
    if BROKER_MEMORY_FILE.exists():
        try:
            raw = json.loads(BROKER_MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for raw_key, entry in raw.items():
                    if not isinstance(entry, dict):
                        continue
                    key = _normalize_broker_key(entry.get("broker_name") or raw_key)
                    if not key:
                        continue
                    tag = entry.get("tag") or (
                        "Fast Pay" if entry.get("trust_status") == "trusted" else ("Avoid" if entry.get("trust_status") == "risky" else "Delayed")
                    )
                    avg_days = int(entry.get("avg_pay_days", 7))
                    merged[key] = {
                        "broker_name": str(entry.get("broker_name") or key.title()).strip(),
                        "tag": tag,
                        "avg_pay_days": avg_days,
                        "note": str(entry.get("note") or ""),
                        "trust_status": entry.get("trust_status") or _tag_to_trust_status(tag),
                        "trips": int(entry.get("trips", 1)),
                        "updated_by_user": bool(entry.get("updated_by_user", True)),
                    }
        except Exception as exc:
            logger.warning("Failed to read %s: %s", BROKER_MEMORY_FILE.name, exc)
    return merged


def _save_broker_memory_to_disk() -> None:
    """Persist current broker ratings to broker_memory.json."""
    try:
        BROKER_MEMORY_FILE.write_text(
            json.dumps(BROKER_MEMORY, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Failed to write %s: %s", BROKER_MEMORY_FILE.name, exc)


BROKER_MEMORY: dict[str, dict[str, Any]] = _load_broker_memory_from_disk()
if not BROKER_MEMORY_FILE.exists():
    _save_broker_memory_to_disk()

TRUCK_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "Ashok Leyland AVTR 2820": {"truck_type": "10-Tyre Open", "max_payload_tons": 17.5, "mileage": 4.0},
    "Ashok Leyland Ecomet 1615 HE": {"truck_type": "20ft Container", "max_payload_tons": 10.8, "mileage": 6.5},
    "Tata Ultra 1918.T": {"truck_type": "6-Tyre Open", "max_payload_tons": 12.5, "mileage": 5.5},
    "Ashok Leyland Partner 6 Tyre": {"truck_type": "6-Tyre Open", "max_payload_tons": 4.8, "mileage": 8.5},
}

DEMO_FLEET_PROFILE: dict[str, Any] = {
    "owner_name": "Ramesh Reddy",
    "mobile": "+91 98480 12345",
    "transport_name": "Ramesh Transport",
    "home_base_city": "Hyderabad",
    "preferred_language": "Hinglish",
    "fleet_size": 3,
    "trucks": [
        {
            "id": "T1",
            "vehicle_number": "TS 07 UB 4521",
            "model_name": "Ashok Leyland AVTR 2820",
            "truck_type": "10-Tyre Open",
            "max_payload_tons": 17.5,
            "mileage": 4.0,
            "base": "Hyderabad",
            "current_empty_city": "Pune",
            "current_city": "Pune",
            "destination_city": "Hyderabad",
            "status": "EMPTY",
            "min_margin_km": 18.0,
            "booked_load_id": None,
            "booked_broker": None,
            "booked_bachat": None,
            "booked_rate_inr": None,
            "outbound_broker": None,
            "outbound_rate_inr": None,
            "outbound_cargo": None,
        },
        {
            "id": "T2",
            "vehicle_number": "TS 08 CD 9912",
            "model_name": "Tata Ultra 1918.T",
            "truck_type": "6-Tyre Open",
            "max_payload_tons": 12.5,
            "mileage": 5.5,
            "base": "Hyderabad",
            "current_empty_city": "Hyderabad",
            "current_city": "Hyderabad",
            "destination_city": None,
            "status": "AT_BASE",
            "min_margin_km": 18.0,
            "booked_load_id": None,
            "booked_broker": None,
            "booked_bachat": None,
            "booked_rate_inr": None,
            "outbound_broker": None,
            "outbound_rate_inr": None,
            "outbound_cargo": None,
        },
        {
            "id": "T3",
            "vehicle_number": "TS 09 EF 1104",
            "model_name": "Ashok Leyland AVTR 2820",
            "truck_type": "10-Tyre Open",
            "max_payload_tons": 17.5,
            "mileage": 4.0,
            "base": "Hyderabad",
            "current_empty_city": "Wadi",
            "current_city": "Wadi",
            "destination_city": "Wadi",
            "status": "ON_TRIP",
            "min_margin_km": 18.0,
            "booked_load_id": None,
            "booked_broker": None,
            "booked_bachat": None,
            "booked_rate_inr": None,
            "outbound_broker": "Deccan Cement Logistics",
            "outbound_rate_inr": 28500,
            "outbound_cargo": "10-Tyre Open — Cement Bags",
        },
    ],
}

FLEET_SESSION: dict[str, Any] = {
    "logged_in": False,
    "profile": None,
    "active_truck_id": None,
    "todays_fleet_bachat": 0,
    "booked_trips": [],
    "fleet_kpis": {"todays_bachat": 0, "empty_km_avoided": 0, "pending_pod_balance": 0},
}


def _compute_pending_pod_inr(gross_rate: float, payment_terms: str, payment_days: int) -> int:
    """Estimate pending POD balance from load bhaada and payment terms."""
    rate = float(gross_rate or 0)
    if rate <= 0:
        return 0
    terms = str(payment_terms or "")
    adv_match = re.search(r"(\d{1,2})\s*%\s*adv", terms, flags=re.I)
    if adv_match:
        adv_pct = max(0, min(100, int(adv_match.group(1))))
        return int(round(rate * ((100 - adv_pct) / 100.0)))
    if int(payment_days or 0) <= 2 and re.search(r"cash|upi|spot", terms, flags=re.I):
        return 0
    return int(round(rate * 0.2))


def _compute_fleet_kpis(booked_trips: list[dict[str, Any]]) -> dict[str, int]:
    """Compute fleet-wide ROI KPIs across all booked outbound and return trips."""
    todays_bachat = sum(int(t.get("asli_bachat") or 0) for t in booked_trips)
    empty_km_avoided = sum(
        int(t.get("distance_km") or 0)
        for t in booked_trips
        if t.get("trip_type") == "return"
    )
    pending_pod_balance = sum(int(t.get("pending_pod") or 0) for t in booked_trips)
    return {
        "todays_bachat": todays_bachat,
        "empty_km_avoided": empty_km_avoided,
        "pending_pod_balance": pending_pod_balance,
    }


def _sync_fleet_kpis() -> dict[str, int]:
    """Recompute and sync FLEET_SESSION KPI totals from booked_trips."""
    trips = FLEET_SESSION.setdefault("booked_trips", [])
    kpis = _compute_fleet_kpis(trips)
    FLEET_SESSION["fleet_kpis"] = kpis
    FLEET_SESSION["todays_fleet_bachat"] = kpis["todays_bachat"]
    return kpis

TELEMETRY: dict[str, Any] = {
    "total_sie_calls": 0,
    "total_groq_calls": 0,
    "est_usd_cost": 0.0,
    "last_latency_ms": 0.0,
    "rerank_mode": "pending",
    "sie_configured": bool(SIE_API_KEY),
    "groq_configured": bool(GROQ_API_KEY),
    "last_chain": [],
    "model_calls": {
        "GLM-OCR": 0,
        "GLiNER": 0,
        "BGE-Reranker": 0,
        "Groq": 0,
    },
}

_sie_client: SIEClient | None = None
_groq_client: Groq | None = None
_active_reranker_model: str = RERANKER_MODEL


def get_sie_client() -> SIEClient | None:
    """Lazily initialize the Superlinked SIE client when SIE_API_KEY is present."""
    global _sie_client
    if not SIE_API_KEY:
        return None
    if _sie_client is None:
        try:
            _sie_client = SIEClient(api_key=SIE_API_KEY)
        except Exception as exc:
            logger.warning("Failed to initialize SIEClient: %s", exc)
            return None
    return _sie_client


def get_groq_client() -> Groq | None:
    """Lazily initialize the Groq client when GROQ_API_KEY is present in env/.env."""
    global _groq_client, GROQ_API_KEY
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        load_dotenv(override=False)
        api_key = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_API_KEY = api_key
    TELEMETRY["groq_configured"] = bool(api_key)
    if not api_key:
        return None
    if _groq_client is None:
        try:
            _groq_client = Groq(api_key=api_key)
        except Exception as exc:
            print("GROQ ERROR:", exc)
            logger.warning("Failed to initialize Groq client: %s", exc)
            return None
    return _groq_client


def _extract_sie_cost(res: Any, fallback_usd: float) -> float:
    """Read committed SIE credits when provided, otherwise return conservative estimate."""
    if isinstance(res, dict):
        req = res.get("request")
        if isinstance(req, dict):
            decimal_str = req.get("credits_debited_decimal")
            if decimal_str is not None:
                try:
                    # 1 SIE credit ≈ $0.001 USD estimate when gateway reports credits
                    return float(decimal_str) * 0.001
                except (TypeError, ValueError):
                    pass
            debited = req.get("credits_debited")
            if isinstance(debited, (int, float)) and debited > 0:
                return float(debited) * 0.001
    return fallback_usd


def _record_sie_call(model_label: str, res: Any, latency_ms: float, fallback_usd: float) -> None:
    """Update live SIE telemetry counters."""
    TELEMETRY["total_sie_calls"] += 1
    TELEMETRY["est_usd_cost"] = round(TELEMETRY["est_usd_cost"] + _extract_sie_cost(res, fallback_usd), 6)
    TELEMETRY["last_latency_ms"] = round(latency_ms, 1)
    if model_label in TELEMETRY["model_calls"]:
        TELEMETRY["model_calls"][model_label] += 1


def _extract_ocr_text_from_sie(res: Any) -> str:
    """Extract OCR text across both raw SIE items[] and SDK ExtractResult shapes."""
    item0: dict[str, Any] = {}
    if isinstance(res, dict) and isinstance(res.get("items"), list) and res["items"]:
        item0 = res["items"][0]
    elif isinstance(res, list) and res:
        item0 = res[0]
    elif isinstance(res, dict):
        item0 = res

    if isinstance(item0.get("text"), str) and item0["text"].strip():
        return item0["text"].strip()

    data = item0.get("data")
    if isinstance(data, dict):
        for key in ("text", "markdown", "content"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    entities = item0.get("entities")
    if isinstance(entities, list) and entities:
        parts = [e.get("text", "").strip() for e in entities if isinstance(e, dict) and e.get("text")]
        if parts:
            return "\n".join(parts)

    return ""


def _extract_entities_from_sie(res: Any) -> list[dict[str, Any]]:
    """Extract GLiNER entities from either res['items'][0]['entities'] or ExtractResult."""
    if isinstance(res, dict) and isinstance(res.get("items"), list) and res["items"]:
        raw_entities = res["items"][0].get("entities", [])
    elif isinstance(res, list) and res:
        raw_entities = res[0].get("entities", [])
    elif isinstance(res, dict):
        raw_entities = res.get("entities", [])
    else:
        raw_entities = []

    cleaned: list[dict[str, Any]] = []
    for ent in raw_entities:
        if isinstance(ent, dict):
            cleaned.append(
                {
                    "text": str(ent.get("text", "")).strip(),
                    "label": str(ent.get("label", "")).strip(),
                    "score": round(float(ent.get("score", 0.0)), 3),
                }
            )
    return cleaned


class OwnerSettings(BaseModel):
    mileage: float = Field(default=4.0, gt=0.5, le=25.0)
    diesel_rate: float = Field(default=95.0, gt=20.0, le=250.0)
    toll_inr: float = Field(default=2400.0, ge=0.0)
    bhatta_inr: float = Field(default=1500.0, ge=0.0)
    min_margin_km: float = Field(default=18.0, ge=0.0)
    truck_type: str = Field(default="10-Tyre Open")
    max_payload_tons: float | None = Field(default=17.5, gt=0.5, le=60.0)
    origin: str = Field(default="Pune")
    destination: str = Field(default="Hyderabad")
    pinned_load_id: str | None = None


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=5)
    distance_km: int | None = Field(default=None, gt=0)
    deadhead_km: int | None = Field(default=None, ge=0)
    payment_days: int | None = Field(default=None, ge=0)


class NegotiateRequest(BaseModel):
    load_id: str
    mileage: float = Field(default=4.0, gt=0.5, le=25.0)
    diesel_rate: float = Field(default=95.0, gt=20.0, le=250.0)
    toll_inr: float = Field(default=2400.0, ge=0.0)
    bhatta_inr: float = Field(default=1500.0, ge=0.0)
    min_margin_km: float = Field(default=18.0, ge=0.0)


class BookLoadRequest(BaseModel):
    accepted_rate_inr: int | None = Field(default=None, gt=0)
    truck_id: str | None = None
    mileage: float | None = Field(default=None, gt=0.5, le=25.0)
    diesel_rate: float = Field(default=95.0, gt=20.0, le=250.0)
    toll_inr: float = Field(default=2400.0, ge=0.0)
    bhatta_inr: float = Field(default=1500.0, ge=0.0)
    min_margin_km: float | None = Field(default=None, ge=0.0)


class PaymentFeedbackRequest(BaseModel):
    outcome: Literal["on_time", "delayed_30_plus"]


class RateBrokerRequest(BaseModel):
    broker_name: str = Field(..., min_length=2)
    tag: Literal["Fast Pay", "Delayed", "Avoid"]
    avg_pay_days: int | None = Field(default=None, ge=0, le=365)
    note: str = Field(default="")


class TruckProfile(BaseModel):
    id: str | None = None
    vehicle_number: str = Field(..., min_length=3)
    model_name: str = Field(default="Ashok Leyland AVTR 2820")
    truck_type: str | None = None
    max_payload_tons: float | None = Field(default=None, gt=0.5, le=60.0)
    mileage: float | None = Field(default=None, gt=0.5, le=25.0)
    base: str | None = None
    current_empty_city: str | None = None
    current_city: str | None = None
    destination_city: str | None = None
    status: Literal["EMPTY", "AT_BASE", "ON_TRIP", "LOADED_RETURN"] | None = None
    min_margin_km: float = Field(default=18.0, ge=0.0)
    booked_load_id: str | None = None
    booked_broker: str | None = None
    booked_bachat: int | None = None
    booked_rate_inr: int | None = None
    outbound_broker: str | None = None
    outbound_rate_inr: int | None = None
    outbound_cargo: str | None = None


class FleetProfile(BaseModel):
    owner_name: str = Field(..., min_length=2)
    mobile: str = Field(..., min_length=6)
    transport_name: str = Field(default="")
    home_base_city: str = Field(default="Hyderabad")
    preferred_language: str = Field(default="Hinglish")
    fleet_size: int = Field(default=1, ge=1, le=25)
    trucks: list[TruckProfile] = Field(..., min_length=1)
    active_truck_id: str | None = None
    booked_trips: list[dict[str, Any]] | None = None


class SelectTruckRequest(BaseModel):
    truck_id: str


class DispatchTruckRequest(BaseModel):
    truck_id: str
    destination_city: str = Field(..., min_length=2)
    outbound_broker: str | None = None
    outbound_rate_inr: int | None = Field(default=None, gt=0)
    outbound_cargo: str | None = None


class TruckActionRequest(BaseModel):
    truck_id: str


class UpdateTruckSettingsRequest(BaseModel):
    truck_id: str | None = None
    mileage: float = Field(..., gt=0.5, le=20.0)
    min_margin_km: float = Field(..., ge=0.0)


def calculate_margin(
    gross_rate_inr: float,
    distance_km: float,
    deadhead_km: float,
    mileage: float,
    diesel_rate: float,
    toll_inr: float,
    bhatta_inr: float,
    min_margin_km: float,
) -> dict[str, Any]:
    """Deterministic trucking margin & target rate calculator."""
    total_run_km = distance_km + deadhead_km
    diesel_liters = total_run_km / mileage
    diesel_cost = diesel_liters * diesel_rate
    deadhead_diesel_cost = (deadhead_km / mileage) * diesel_rate
    total_kharcha = diesel_cost + toll_inr + bhatta_inr
    asli_bachat = gross_rate_inr - total_kharcha
    bachat_per_km = asli_bachat / distance_km if distance_km > 0 else 0.0

    raw_target = total_kharcha + (min_margin_km * distance_km)
    target_rate = int(round(raw_target / 100.0) * 100)
    counter_offer_bhaada = (
        int(math.ceil(raw_target / 500.0) * 500)
        if bachat_per_km < min_margin_km
        else None
    )

    return {
        "gross_rate_inr": int(round(gross_rate_inr)),
        "distance_km": int(round(distance_km)),
        "deadhead_km": int(round(deadhead_km)),
        "total_run_km": int(round(total_run_km)),
        "diesel_liters": round(diesel_liters, 1),
        "diesel_cost": round(diesel_cost, 0),
        "deadhead_diesel_cost": round(deadhead_diesel_cost, 0),
        "toll_inr": round(toll_inr, 0),
        "bhatta_inr": round(bhatta_inr, 0),
        "total_kharcha": round(total_kharcha, 0),
        "asli_bachat": round(asli_bachat, 0),
        "bachat_per_km": round(bachat_per_km, 2),
        "target_rate": target_rate,
        "counter_offer_bhaada": counter_offer_bhaada,
        "min_margin_km": min_margin_km,
    }


def _latest_6am_ist_epoch(now_ts: float | None = None) -> float:
    """Return Unix timestamp of the most recent 06:00 AM IST (UTC+05:30)."""
    ref = now_ts if now_ts is not None else time.time()
    ist_offset = 5.5 * 3600.0
    ist_struct = time.gmtime(ref + ist_offset)
    # 06:00 AM of current IST calendar day converted back to UTC epoch
    day_6am_ist_as_utc = time.mktime((ist_struct.tm_year, ist_struct.tm_mon, ist_struct.tm_mday, 6, 0, 0, 0, 0, 0)) - time.timezone
    target_epoch = day_6am_ist_as_utc - ist_offset
    if ref < target_epoch:
        target_epoch -= 86400.0
    return target_epoch


def get_verified_diesel_rate(city: str | None) -> tuple[float, str, str]:
    """Return verified fallback (price_inr, state_name, canonical_city) for Indian transport hubs."""
    key = _normalize_city_name(city or "")
    if key in VERIFIED_DIESEL_RATES_BY_CITY:
        rate, state_name = VERIFIED_DIESEL_RATES_BY_CITY[key]
        disp = CANONICAL_CITY_DISPLAY.get(key, key.title())
        return rate, state_name, disp
    return 98.55, "Maharashtra", (CANONICAL_CITY_DISPLAY.get(key, city or "Pune"))


def get_live_or_verified_diesel_rate(city: str | None) -> dict[str, Any]:
    """Return 24h / 6 AM IST cached diesel rate with silent fallback to verified state-wise rates."""
    rate, state_name, disp_city = get_verified_diesel_rate(city)
    cache_key = _normalize_city_name(disp_city) or "pune"
    now_ts = time.time()
    cutoff = _latest_6am_ist_epoch(now_ts)
    cached = DIESEL_PRICE_CACHE.get(cache_key)
    if cached and cached["fetched_at"] >= cutoff and (now_ts - cached["fetched_at"]) < 86400.0:
        return cached

    entry = {
        "city": disp_city,
        "state": state_name,
        "diesel_rate": round(float(rate), 2),
        "source": "verified_state_rate",
        "fetched_at": now_ts,
    }
    DIESEL_PRICE_CACHE[cache_key] = entry
    return entry


def get_truck_axle_class(model_name: str | None = None, truck_type: str | None = None) -> str:
    """Classify truck into NHAI toll axle classes: LCV (1.8/km), 2-Axle (3.4/km), or 3-Axle (4.2/km)."""
    combo = f"{model_name or ''} {truck_type or ''}".lower()
    if "partner" in combo or "lcv" in combo or "4.8" in combo:
        return "LCV"
    if any(tok in combo for tok in ("avtr", "2820", "10-tyre", "10 tyre", "10-wheeler", "3-axle")):
        return "3-Axle"
    return "2-Axle"


def calculate_axle_toll_inr(
    origin: str,
    destination: str,
    distance_km: float,
    model_name: str | None = None,
    truck_type: str | None = None,
) -> tuple[int, str, bool]:
    """Compute one-way NHAI FASTag toll from route + truck axle class (scaling verified 2-Axle corridors)."""
    axle_class = get_truck_axle_class(model_name, truck_type)
    axle_rate = AXLE_TOLL_RATES_PER_KM.get(axle_class, 3.4)
    o_key = _normalize_city_name(origin)
    d_key = _normalize_city_name(destination)

    base_2axle = VERIFIED_2AXLE_TOLLS.get((o_key, d_key)) or VERIFIED_2AXLE_TOLLS.get((d_key, o_key))
    if base_2axle is not None:
        if axle_class == "2-Axle":
            return int(base_2axle), axle_class, True
        scaled = int(round(float(base_2axle) * (axle_rate / AXLE_TOLL_RATES_PER_KM["2-Axle"])))
        return scaled, axle_class, True

    dist = max(0.0, float(distance_km or 0))
    if dist <= 0 and o_key and d_key and o_key != d_key:
        dist = float(_lookup_route_distance(origin, destination))
    computed = int(round(dist * axle_rate)) if dist > 0 else DEFAULT_FALLBACK_TOLL_INR
    return computed, axle_class, False


def calculate_route_bhatta_inr(distance_km: float) -> tuple[int, int]:
    """Return (bhatta_inr, trip_days) using tripDays = max(1, ceil(distanceKm / 400)) * 750."""
    dist = max(1.0, float(distance_km or 0))
    trip_days = max(1, int(math.ceil(dist / 400.0)))
    return trip_days * 750, trip_days


def compute_eta_and_no_entry(
    distance_km: float,
    destination: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute realistic highway ETA at 45 km/h and daytime heavy-vehicle No-Entry flag (08:00-21:00)."""
    ref_now = now or datetime.now()
    eta_hours = round(max(0.0, float(distance_km)) / 45.0, 1)
    arrival_dt = ref_now + timedelta(hours=eta_hours)
    dest_key = _normalize_city_name(destination)
    in_daytime_window = (8, 0) <= (arrival_dt.hour, arrival_dt.minute) <= (21, 0)
    no_entry_warning = (
        "⚠️ Arrives during daytime No-Entry (8 AM–9 PM)"
        if dest_key in NO_ENTRY_HUBS and in_daytime_window
        else None
    )
    return {
        "eta_hours": eta_hours,
        "eta_arrival_time": arrival_dt.strftime("%I:%M %p, %d %b").lstrip("0"),
        "eta_arrival_iso": arrival_dt.isoformat(timespec="minutes"),
        "no_entry_warning": no_entry_warning,
    }


TRUCK_MODEL_MATCHERS: list[tuple[str, re.Pattern[str]]] = [
    ("Ashok Leyland AVTR 2820", re.compile(r"\b(?:ashok\s*leyland\s*)?(?:avtr\s*2820|avtr|2820)\b", re.I)),
    ("Ashok Leyland Ecomet 1615 HE", re.compile(r"\b(?:ashok\s*leyland\s*)?(?:ecomet\s*1615(?:\s*he)?|ecomet|1615\s*he)\b", re.I)),
    ("Tata Ultra 1918.T", re.compile(r"\b(?:tata\s*ultra(?:\s*1918(?:\.?t)?)?|ultra\s*1918(?:\.?t)?|1918\.?t)\b", re.I)),
    ("Ashok Leyland Partner 6 Tyre", re.compile(r"\b(?:ashok\s*leyland\s*)?(?:partner\s*6\s*tyre|partner\s*6-?tyre|\bpartner\b)", re.I)),
]

CITY_COORDS_DEG: dict[str, tuple[float, float]] = {
    "hyderabad": (17.3850, 78.4867),
    "pune": (18.5204, 73.8567),
    "mumbai": (19.0760, 72.8777),
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
    "solapur": (17.6599, 75.9064),
    "wadi": (17.0500, 77.0000),
    "vijayawada": (16.5062, 80.6480),
    "zaheerabad": (17.6815, 77.6074),
    "humnabad": (17.7720, 77.1300),
    "omerga": (17.8400, 76.6200),
    "bidar": (17.9104, 77.5199),
    "delhi": (28.6139, 77.2090),
    "nagpur": (21.1458, 79.0882),
    "ahmedabad": (23.0225, 72.5714),
    "surat": (21.1702, 72.8311),
    "kolhapur": (16.7050, 74.2433),
    "nashik": (19.9975, 73.7898),
    "aurangabad": (19.8762, 75.3433),
    "hubballi": (15.3647, 75.1240),
    "belagavi": (15.8497, 74.4977),
    "kolkata": (22.5726, 88.3639),
}


def _canonical_truck_model(model_text: str | None) -> str:
    """Resolve model alias/substring to one of the 4 canonical preset names, or empty string."""
    txt = (model_text or "").strip()
    if not txt:
        return ""
    for canonical, _ in TRUCK_MODEL_MATCHERS:
        if txt.lower() == canonical.lower():
            return canonical
    for canonical, pat in TRUCK_MODEL_MATCHERS:
        if pat.search(txt):
            return canonical
    return ""


def _estimate_city_distance_km(city_a: str | None, city_b: str | None) -> int:
    """Estimate highway distance between two Indian cities (0 for same city, table or Haversine*1.25)."""
    a = _normalize_city_name(city_a or "")
    b = _normalize_city_name(city_b or "")
    if not a or not b:
        return 9999
    if a == b:
        return 0
    direct = CORRIDOR_DISTANCES_KM.get((a, b)) or CORRIDOR_DISTANCES_KM.get((b, a))
    if direct is not None:
        return int(direct)
    ca = CITY_COORDS_DEG.get(a)
    cb = CITY_COORDS_DEG.get(b)
    if ca and cb:
        lat1, lon1 = math.radians(ca[0]), math.radians(ca[1])
        lat2, lon2 = math.radians(cb[0]), math.radians(cb[1])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        km = 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))
        return max(10, int(round(km * 1.25)))
    return 9999


def _normalize_truck_category(truck_type: str) -> str:
    """Map body/cargo labels into compatible categories (open_body vs container_body vs trailer)."""
    t = (truck_type or "").strip().lower()
    if any(tok in t for tok in ("container", "20ft", "32ft", "closed", "fmcg", "pharma", "e-commerce", "ecommerce", "ecomet")):
        return "container_body"
    if any(tok in t for tok in ("trailer", "40ft")):
        return "trailer"
    if any(tok in t for tok in ("open", "tarpaulin", "bulk", "general", "tyre", "wheeler", "16t", "16 t", "16-ton", "16 ton", "10t", "12t", "8t", "6-tyre", "10-tyre", "eicher", "avtr", "ultra", "partner")):
        return "open_body"
    return "open_body" if not t else re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def _normalize_body_subtype(truck_type: str | None) -> str:
    """Resolve granular body subtype: container_body, trailer, 6_tyre_open, 10_tyre_open, or generic_open."""
    t = (truck_type or "").strip().lower()
    if not t:
        return ""
    if any(tok in t for tok in ("container", "20ft", "32ft", "closed", "fmcg", "pharma", "e-commerce", "ecommerce", "ecomet")):
        return "container_body"
    if any(tok in t for tok in ("trailer", "40ft")):
        return "trailer"
    if re.search(r"\b(?:6\s*[-]?\s*(?:tyre|wheeler)|ultra|1918|partner)\b", t):
        return "6_tyre_open"
    if re.search(r"\b(?:10\s*[-]?\s*(?:tyre|wheeler)|avtr|2820)\b", t):
        return "10_tyre_open"
    if any(tok in t for tok in ("open", "tarpaulin", "bulk", "general", "eicher", "16t", "16 t", "16-ton", "16 ton", "12t", "10t", "8t")):
        return "generic_open"
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def _subtypes_compatible(load_sub: str, truck_sub: str) -> bool:
    """Check whether load body subtype is compatible with truck body subtype."""
    if not load_sub or not truck_sub:
        return True
    if load_sub == "generic_open":
        return truck_sub in {"generic_open", "6_tyre_open", "10_tyre_open"}
    if truck_sub == "generic_open":
        return load_sub in {"generic_open", "6_tyre_open", "10_tyre_open"}
    return load_sub == truck_sub


def _trucks_compatible(
    load_truck_type: str | None,
    selected_truck_type: str | None,
    load_truck_model: str | None = None,
    selected_truck_model: str | None = None,
) -> bool:
    """Return True if load body/model requirement is compatible with selected truck."""
    req_model = _canonical_truck_model(load_truck_model)
    sel_model = _canonical_truck_model(selected_truck_model)
    if req_model and sel_model and req_model != sel_model:
        # Different explicit preset model (unless same specific wheeler subtype like Partner vs Ultra when no model mismatch issues)
        req_preset_sub = _normalize_body_subtype(TRUCK_MODEL_PRESETS[req_model]["truck_type"])
        sel_sub = _normalize_body_subtype(selected_truck_type or TRUCK_MODEL_PRESETS[sel_model]["truck_type"])
        if req_preset_sub != sel_sub:
            return False

    if not load_truck_type or not selected_truck_type:
        return True
    if _normalize_truck_category(load_truck_type) != _normalize_truck_category(selected_truck_type):
        return False
    return _subtypes_compatible(
        _normalize_body_subtype(load_truck_type),
        _normalize_body_subtype(selected_truck_type),
    )


def _infer_load_tonnage(load: dict[str, Any]) -> float:
    """Return explicit load tonnage or infer numeric tons from load truck_type if specified."""
    try:
        explicit = float(load.get("tonnage") or 0.0)
        if explicit > 0:
            return round(explicit, 2)
    except (TypeError, ValueError):
        pass
    m = re.search(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:T\b|MT\b|Ton(?:s|ne|nes)?\b)", str(load.get("truck_type") or ""), flags=re.I)
    return round(float(m.group(1)), 2) if m else 0.0


def classify_load(
    margin: dict[str, Any],
    deadhead_km: float,
    payment_days: int,
    min_margin_km: float,
    load_truck_type: str | None = None,
    selected_truck_type: str | None = None,
    broker_tag: str | None = None,
    broker_name: str | None = None,
    load_tonnage: float = 0.0,
    max_payload_tons: float | None = None,
    load_truck_model: str | None = None,
    selected_truck_model: str | None = None,
) -> dict[str, Any]:
    """Classify load strictly by net profit vs floor, payload limit, body/model match, and Avoid tag."""
    net_rate = float(margin["bachat_per_km"])
    asli_bachat = float(margin["asli_bachat"])

    red_reasons: list[str] = []
    truck_mismatch = bool(
        (load_truck_type or load_truck_model)
        and (selected_truck_type or selected_truck_model)
        and not _trucks_compatible(
            load_truck_type,
            selected_truck_type,
            load_truck_model=load_truck_model,
            selected_truck_model=selected_truck_model,
        )
    )
    truck_overload = bool(
        max_payload_tons is not None and load_tonnage > 0 and float(load_tonnage) > float(max_payload_tons)
    )
    broker_avoid = (broker_tag or "").strip().lower() == "avoid"

    if truck_mismatch:
        needed_lbl = f"{load_truck_model} ({load_truck_type})" if load_truck_model and load_truck_type else (load_truck_model or load_truck_type)
        sel_lbl = f"{selected_truck_model} ({selected_truck_type})" if selected_truck_model and selected_truck_type else (selected_truck_model or selected_truck_type)
        red_reasons.append(
            f"Truck mismatch: Load needs {needed_lbl}, selected truck is {sel_lbl}"
        )

    if truck_overload:
        red_reasons.append(
            f"Payload Overload: Load is {load_tonnage:g}T, max payload is {float(max_payload_tons):g}T"
        )

    if broker_avoid:
        b_label = broker_name or "Broker"
        red_reasons.append(
            f"Broker tagged Avoid: {b_label} ({payment_days}d avg pay)"
        )

    if asli_bachat <= 0:
        red_reasons.append(
            f"Net ₹{net_rate:.1f}/km vs floor ₹{min_margin_km:.0f}/km (Loss: -₹{abs(int(round(asli_bachat))):,})"
        )

    if red_reasons:
        banner = "TRUCK MISMATCH" if truck_mismatch else ("PAYLOAD OVERLOAD" if truck_overload else "SKIP — NUKSAN / AVOID")
        action_lbl = "Auto-Flagged: Skip (Truck Mismatch)" if truck_mismatch else ("Auto-Flagged: Skip (Overload)" if truck_overload else "Auto-Flagged: Skip")
        return {
            "status": "RED",
            "banner": banner,
            "action_label": action_lbl,
            "reasons": red_reasons,
            "priority": 2,
            "truck_mismatch": truck_mismatch,
            "truck_overload": truck_overload,
        }

    if net_rate < min_margin_km:
        ask_rate = margin.get("counter_offer_bhaada") or margin.get("target_rate") or margin["gross_rate_inr"]
        yellow_reasons = [
            f"Net ₹{net_rate:.1f}/km vs floor ₹{min_margin_km:.0f}/km — ₹{int(ask_rate):,} maango"
        ]
        if deadhead_km > 35:
            yellow_reasons.append(f"Note: {int(deadhead_km)} km pickup door hai")
        if payment_days > 14:
            yellow_reasons.append(f"Note: {payment_days}-day credit terms")
        return {
            "status": "YELLOW",
            "banner": "NEGOTIATE — RATE KAM HAI",
            "action_label": "Send Counter on WhatsApp",
            "reasons": yellow_reasons,
            "priority": 1,
            "truck_mismatch": False,
            "truck_overload": False,
        }

    green_reasons = [
        f"Net ₹{net_rate:.1f}/km vs floor ₹{min_margin_km:.0f}/km (+₹{int(round(asli_bachat)):,} Asli Bachat)",
        f"{int(deadhead_km)} km deadhead + {payment_days}-day pay",
    ]
    if deadhead_km > 35:
        green_reasons.append(f"Note: {int(deadhead_km)} km pickup door hai")
    return {
        "status": "GREEN",
        "banner": "SAFE — LELO",
        "action_label": "Book Load",
        "reasons": green_reasons,
        "priority": 0,
        "truck_mismatch": False,
        "truck_overload": False,
    }


def _clean_whatsapp_text(raw_text: str) -> str:
    """Strip emojis, WhatsApp markdown, zero-width chars, and messy formatting while keeping Indic scripts."""
    text = raw_text or ""
    # Normalize route arrows (including long ASCII arrows like ----> or ====>) before stripping symbols
    text = re.sub(r"(?:➡️|➡|➜|➔|➤|⇒|→|-+>|==+>)", " -> ", text)
    # Remove WhatsApp formatting wrappers & zero-width chars
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff\ufe0e\ufe0f]", "", text)
    text = re.sub(r"[*_~`▪️🔹🔸●•]+", " ", text)
    # Keep ASCII, common rupee/math symbols, and Indic script blocks (\u0900-\u0DFF); drop pictographs/emojis
    cleaned_chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 128 or 0x0900 <= code <= 0x0DFF or ch in {"₹", "–", "—", "’", "‘", "“", "”"}:
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    normalized_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in "".join(cleaned_chars).splitlines()]
    return "\n".join(ln for ln in normalized_lines if ln).strip()


def _extract_4_to_6_digit_rate(text: str, gliner_rate_text: str | None = None) -> int:
    """Python regex sanity check for 4-6 digit INR freight rates."""
    # Strip 10-digit Indian phone numbers (including spaced/dashed 5+5) and tonnage tokens before scanning
    sanitized = re.sub(r"(?:\+?91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b", " ", text)
    sanitized = re.sub(r"\b\d{1,2}\s*(?:t|ton|tons|tonne|tonnes|tyre|chakka)\b", " ", sanitized, flags=re.I)

    def _parse_int_candidates(snippet: str) -> list[int]:
        matches = re.findall(r"(?<!\d)(\d{1,3}(?:,\d{2,3})+|\d{4,6})(?!\d)", snippet)
        vals: list[int] = []
        for raw in matches:
            num = int(raw.replace(",", ""))
            if 1000 <= num <= 999999:
                vals.append(num)
        return vals

    # 1. Sanity check GLiNER's extracted rate entity first
    if gliner_rate_text:
        gliner_vals = _parse_int_candidates(gliner_rate_text)
        if gliner_vals:
            return gliner_vals[0]

    # 2. Prefer numbers with explicit 'k' freight shorthand (e.g. "33.5k", "Bhaada 33.5k")
    kw_k_match = re.search(
        r"(?:₹|rs\.?|inr|bhaada|bhada|rate|freight|amount|milega|offer)[:\s\-]*(?:rs\.?|₹)?\s*(\d{1,3}(?:\.\d{1,2})?)\s*k\b",
        sanitized,
        flags=re.I,
    )
    if kw_k_match:
        val = int(round(float(kw_k_match.group(1)) * 1000))
        if 1000 <= val <= 999999:
            return val

    # 3. Prefer 4-6 digit numbers adjacent to freight/INR keywords
    keyword_pattern = (
        r"(?:₹|rs\.?|inr|bhaada|bhada|rate|freight|amount|milega|offer)"
        r"[:\s\-]*(?:rs\.?|₹)?\s*(\d{1,3}(?:,\d{2,3})+|\d{4,6})(?!\d)"
    )
    kw_matches = re.findall(keyword_pattern, sanitized, flags=re.I)
    for raw in kw_matches:
        num = int(raw.replace(",", ""))
        if 1000 <= num <= 999999:
            return num

    # 3. Fallback: number followed by /-
    slash_matches = re.findall(r"(\d{1,3}(?:,\d{2,3})+|\d{4,6})\s*/-", sanitized)
    for raw in slash_matches:
        num = int(raw.replace(",", ""))
        if 1000 <= num <= 999999:
            return num

    # 4. Any standalone 4-6 digit INR candidate (prefer realistic backhaul range >= 5000)
    candidates = _parse_int_candidates(sanitized)
    if candidates:
        plausible = [c for c in candidates if c >= 5000]
        return plausible[0] if plausible else candidates[0]

    # 5. Shorthand like 28.5k or 29k
    k_match = re.search(r"\b(\d{1,3}(?:\.\d{1,2})?)\s*k\b", sanitized, flags=re.I)
    if k_match:
        return int(round(float(k_match.group(1)) * 1000))

    return 26000


def _extract_primary_city(city: str) -> str:
    """Prefer primary city over parenthetical district/hub, e.g. 'Wadi (Kalaburagi)' -> 'Wadi'."""
    primary = re.sub(r"\(.*?\)", "", city or "").strip()
    return primary or (city or "").strip()


def _normalize_city_name(city: str) -> str:
    """Normalize a city/locality string to its canonical lowercase lookup key."""
    cleaned = _extract_primary_city(city).lower()
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ""
    if cleaned in CITY_ALIASES:
        return CITY_ALIASES[cleaned]
    for alias in sorted((k for k in CITY_ALIASES if " " in k), key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", cleaned):
            return CITY_ALIASES[alias]
    tokens = [tok for tok in cleaned.split() if tok not in ROUTE_NOISE_WORDS]
    for tok in tokens:
        if tok in CITY_ALIASES:
            return CITY_ALIASES[tok]
    return tokens[0] if tokens else ""


def _canonicalize_city(raw_city: str) -> str:
    """Clean parentheticals/noise words, reject masked phones (XXXXX), and map to canonical city."""
    if not raw_city:
        return ""
    cleaned = _clean_whatsapp_text(raw_city)
    if not cleaned or re.search(r"x{3,}", cleaned, flags=re.I):
        return ""
    primary = _extract_primary_city(cleaned)
    alpha_tokens = [
        tok for tok in re.findall(r"[A-Za-z]+", primary)
        if tok.lower() not in ROUTE_NOISE_WORDS and not re.search(r"x{3,}", tok, flags=re.I) and len(tok) >= 2
    ]
    if not alpha_tokens:
        # Check parenthetical text only if primary part held no usable tokens
        paren_alpha = [
            tok for tok in re.findall(r"[A-Za-z]+", cleaned)
            if tok.lower() not in ROUTE_NOISE_WORDS and not re.search(r"x{3,}", tok, flags=re.I) and len(tok) >= 2
        ]
        if not paren_alpha:
            return ""
        candidate = " ".join(paren_alpha)
    else:
        candidate = " ".join(alpha_tokens)

    norm_key = _normalize_city_name(candidate)
    if not norm_key or re.search(r"x{3,}", norm_key, flags=re.I):
        return ""
    if norm_key in CANONICAL_CITY_DISPLAY:
        return CANONICAL_CITY_DISPLAY[norm_key]
    return norm_key.title()


def _lookup_route_info(
    origin: str,
    destination: str,
    text_for_fallback: str = "",
    estimated_distance_km: int | None = None,
) -> tuple[int, int]:
    """Resolve highway (distance_km, toll_inr) from table, Groq estimate, text, or safe defaults."""
    o_key = _normalize_city_name(origin)
    d_key = _normalize_city_name(destination)
    route_meta = CORRIDOR_ROUTES.get((o_key, d_key)) or CORRIDOR_ROUTES.get((d_key, o_key))
    if route_meta:
        return route_meta.get("distance_km", DEFAULT_FALLBACK_DISTANCE_KM), route_meta.get("toll_inr", DEFAULT_FALLBACK_TOLL_INR)

    dist_match = re.search(r"(?:distance|route|trip)\s*[:\-]?\s*(\d{3,4})\s*km", text_for_fallback or "", flags=re.I)
    if dist_match:
        return int(dist_match.group(1)), DEFAULT_FALLBACK_TOLL_INR
    if estimated_distance_km and int(estimated_distance_km) >= 30:
        return int(estimated_distance_km), DEFAULT_FALLBACK_TOLL_INR
    return DEFAULT_FALLBACK_DISTANCE_KM, DEFAULT_FALLBACK_TOLL_INR


def _lookup_route_distance(origin: str, destination: str, text_for_fallback: str = "") -> int:
    """Resolve highway distance (km) from city-pair lookup or safe default fallback."""
    dist_km, _ = _lookup_route_info(origin, destination, text_for_fallback)
    return dist_km


def _lookup_route_toll(origin: str, destination: str, text_for_fallback: str = "") -> int:
    """Resolve estimated highway toll (INR) from city-pair lookup or safe default fallback."""
    _, toll_inr = _lookup_route_info(origin, destination, text_for_fallback)
    return toll_inr


def _contains_indic_or_non_ascii(text: str) -> bool:
    """Return True if text contains Indic scripts or non-ASCII text (excluding ₹, arrows, dashes)."""
    for ch in text:
        code = ord(ch)
        if code < 128:
            continue
        if ch in {"₹", "→", "–", "—", "•", "’", "‘", "“", "”"}:
            continue
        return True
    return False


def _detect_script_language_fallback(text: str) -> str:
    """Deterministic script-based language identification fallback."""
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "Kannada"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "Telugu"
    if re.search(r"[\u0900-\u097F]", text):
        marathi_markers = ("आहे", "नाही", "लागेल", "पासून", "पर्यंत", "भाडे", "दिवस", "रुपये")
        return "Marathi" if any(m in text for m in marathi_markers) else "Hindi"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "Tamil"

    hinglish_markers = (
        "bhaada", "bhada", "milega", "gaadi", "khali", "sirf", "din", "chahiye",
        "hai", "hain", "karo", "padega", "door", "paisa", "se ", "me ",
    )
    low = text.lower()
    if any(tok in low for tok in hinglish_markers):
        return "Hinglish"
    return "English"


def run_groq_json_normalizer(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Use Groq LLM (JSON mode) to parse & transliterate messy Hinglish/Kannada/Marathi/Hindi WhatsApp loads."""
    fallback_lang = _detect_script_language_fallback(raw_text or "")
    groq_client = get_groq_client()
    if groq_client is None:
        e = RuntimeError("GROQ_API_KEY is not configured")
        print("GROQ ERROR:", e)
        return None, False

    t0 = time.perf_counter()
    prompt = (
        "You are an expert Indian road freight parser for messy WhatsApp broker messages in Hinglish, Hindi, Marathi, Kannada, Telugu, Tamil, or English.\n"
        "Extract the load details and return ONLY a valid JSON object with these exact keys:\n"
        "- \"language\": primary language of message (\"Kannada\", \"Marathi\", \"Hindi\", \"Telugu\", \"Tamil\", \"Hinglish\", or \"English\")\n"
        "- \"normalized_text\": clean English single-line summary containing origin, destination, truck_type, freight rate in INR digits, deadhead km, tonnage, payment terms, and English-transliterated broker/transport name\n"
        "- \"broker_name\": transliterated English transport/company/broker name (e.g. \"*ಶ್ರೀ ಸಿದ್ದೇಶ್ವರ ಟ್ರಾನ್ಸ್‌ಪೋರ್ಟ್*\" -> \"Shree Siddheshwara Transport\", \"*श्री स्वामी समर्थ ट्रान्सपोर्ट*\" -> \"Shree Swami Samarth Transport\"). Return \"\" if no company/broker name is in the message.\n"
        "- \"origin\": canonical English Indian city name (e.g. \"पुणे\" -> \"Pune\", \"Patancheru\"/\"HYD\" -> \"Hyderabad\", \"Wadi Jn\"/\"Kalaburagi\" -> \"Wadi\"). NEVER use masked phone numbers like XXXXX.\n"
        "- \"destination\": canonical English Indian city name (e.g. \"सोलापूर\" -> \"Solapur\"). NEVER use masked phone numbers like XXXXX.\n"
        "- \"truck_type\": standardized truck body type (e.g. \"10-Tyre Open\", \"20ft Container\", \"6-Tyre Open\", \"6-Wheeler\", \"16T Open\")\n"
        "- \"truck_model\": specific truck model name if mentioned (\"Ashok Leyland AVTR 2820\", \"Ashok Leyland Ecomet 1615 HE\", \"Tata Ultra 1918.T\", or \"Ashok Leyland Partner 6 Tyre\"), otherwise \"\"\n"
        "- \"bhaada\": integer freight rate in INR (0 if not stated)\n"
        "- \"deadhead_km\": integer exact empty pickup/deadhead km mentioned (0 if not mentioned)\n"
        "- \"tonnage\": float cargo weight in tons (0.0 if not stated)\n"
        "- \"payment_terms\": short string (e.g. \"80% adv, 7d POD\" or \"2-day UPI cash\")\n"
        "- \"estimated_distance_km\": realistic highway km integer between origin and destination\n\n"
        f"WhatsApp Message:\n{raw_text.strip()[:2500]}"
    )
    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=400,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        TELEMETRY["total_groq_calls"] += 1
        TELEMETRY["model_calls"]["Groq"] += 1
        TELEMETRY["last_latency_ms"] = round(latency_ms, 1)

        raw_json = (completion.choices[0].message.content or "").strip()
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict):
            raise ValueError("Groq response was not a JSON object")
        parsed.setdefault("language", fallback_lang)
        return parsed, True
    except Exception as e:
        print("GROQ ERROR:", e)
        logger.warning("Groq JSON normalizer failed, falling back to GLiNER + Regex: %s", e)
        return None, False


def _detect_indic_and_normalize(raw_text: str) -> tuple[str, str]:
    """Offline/lightweight script normalization fallback when Groq is unavailable."""
    cleaned = _clean_whatsapp_text(raw_text) or (raw_text or "").strip()
    fallback_lang = _detect_script_language_fallback(cleaned)
    if not _contains_indic_or_non_ascii(cleaned):
        return fallback_lang, cleaned

    offline_map = {
        "ಪುಣೆಯಿಂದ": "Pune to",
        "ಪುಣೆ": "Pune",
        "ವಾಡಿಗೆ": "Wadi",
        "ವಾಡಿ": "Wadi",
        "ಹೈದರಾಬಾದ್": "Hyderabad",
        "ಬೆಂಗಳೂರು": "Bengaluru",
        "ಸೋಲಾಪುರ": "Solapur",
        "ಕಲಬುರಗಿ": "Kalaburagi",
        "ಜಹೀರಾಬಾದ್": "Zaheerabad",
        "ಮುಂಬೈ": "Mumbai",
        "पुण्यापासून": "Pune to",
        "पुणे": "Pune",
        "वाडी": "Wadi",
        "हैदराबाद": "Hyderabad",
        "सोलापुर": "Solapur",
        "सोलापूर": "Solapur",
        "बेंगलुरु": "Bengaluru",
        "कलबुर्गी": "Kalaburagi",
        "जहीराबाद": "Zaheerabad",
        "मुंबई": "Mumbai",
        "పుణె": "Pune",
        "హైదరాబాద్": "Hyderabad",
        "వాడి": "Wadi",
    }
    norm = cleaned
    for src_tok in sorted(offline_map, key=len, reverse=True):
        norm = norm.replace(src_tok, offline_map[src_tok])
    return fallback_lang, norm


def _parse_hinglish_load(
    raw_text: str,
    entities: list[dict[str, Any]],
    source: str,
    overrides: dict[str, int | None] | None = None,
    *,
    normalized_text: str | None = None,
    detected_language: str = "Hinglish",
    groq_data: dict[str, Any] | None = None,
    parse_status: str = "Fallback: GLiNER + Regex",
) -> dict[str, Any]:
    """Combine Groq JSON normalization + GLiNER entities + deterministic regex fallbacks."""
    overrides = overrides or {}
    g = groq_data if isinstance(groq_data, dict) else {}
    parse_text = _clean_whatsapp_text(normalized_text or raw_text) or (normalized_text or raw_text or "").strip()
    entity_map: dict[str, str] = {}
    for ent in entities:
        lbl = ent.get("label", "").lower()
        txt = _clean_whatsapp_text(ent.get("text", "")) or ent.get("text", "").strip()
        if lbl and txt and lbl not in entity_map:
            entity_map[lbl] = txt

    # Freight rate: normalize full integer INR bhaada (convert "33.5" / "33.5k" thousands cleanly)
    gross_rate = 0
    raw_bhaada = g.get("bhaada")
    if raw_bhaada is not None:
        if isinstance(raw_bhaada, str):
            k_str = re.search(r"(\d{1,3}(?:\.\d{1,2})?)\s*k\b", raw_bhaada, flags=re.I)
            if k_str:
                gross_rate = int(round(float(k_str.group(1)) * 1000))
            else:
                num_str = re.sub(r"[^0-9.]", "", raw_bhaada)
                if num_str:
                    val = float(num_str)
                    gross_rate = int(round(val * 1000)) if 0 < val < 500 else int(round(val))
        else:
            try:
                val = float(raw_bhaada)
                if val > 0:
                    gross_rate = int(round(val * 1000)) if val < 500 else int(round(val))
            except (TypeError, ValueError):
                gross_rate = 0
    if not (1000 <= gross_rate <= 999999):
        gross_rate = _extract_4_to_6_digit_rate(parse_text, entity_map.get("freight rate"))

    # Origin & Destination: prefer Groq canonical English cities, else parenthetical-stripped arrow/GLiNER/alias parser
    route_scan_text = re.sub(r"\([^)]*\)", " ", parse_text)
    route_scan_text = re.sub(r"[ \t]+", " ", route_scan_text)

    def _clean_route_endpoint(city_val: str) -> str:
        if not city_val:
            return ""
        clean_val = _clean_whatsapp_text(city_val)
        if clean_val and not re.search(r"x{3,}", clean_val, flags=re.I):
            paren_match = re.search(
                r"\b([A-Za-z][A-Za-z\s]{1,22}?)\s*\([^)]*\b" + re.escape(clean_val) + r"\b[^)]*\)",
                parse_text,
                flags=re.I,
            )
            if paren_match:
                outer = _canonicalize_city(paren_match.group(1))
                if outer:
                    return outer
        return _canonicalize_city(city_val)

    origin = _clean_route_endpoint(str(g.get("origin") or ""))
    destination = _clean_route_endpoint(str(g.get("destination") or ""))
    if origin and destination and origin.lower() == destination.lower():
        origin, destination = "", ""

    structured_from = re.search(
        r"(?:from|origin|pickup)\s*[:\-]\s*([A-Za-z][A-Za-z\s]{1,28}?)(?=\s*(?:->|\bto\b|\bdrop\b|\bunloading\b|[,\n]|$))",
        route_scan_text,
        flags=re.I,
    )
    structured_to = re.search(
        r"(?:to|dest(?:ination)?|drop|unloading)\s*[:\-]\s*([A-Za-z][A-Za-z\s]{1,28}?)(?=\s*(?:\btruck\b|\brate\b|\bbhaada\b|[,\n]|$))",
        route_scan_text,
        flags=re.I,
    )
    route_match = re.search(
        r"\b([A-Za-z][A-Za-z\s]{1,24}?)\s+(?:to|se|->)\s+([A-Za-z][A-Za-z\s]{1,24}?)(?=\s+(?:\d|16T|10-Tyre|12-Tyre|open|container|trailer|bhaada|rate|rs|₹|$)|[,\.\n]|$)",
        route_scan_text,
        flags=re.I,
    )

    if not origin or not destination:
        if structured_from and structured_to:
            origin = origin or _clean_route_endpoint(structured_from.group(1))
            destination = destination or _clean_route_endpoint(structured_to.group(1))
    if (not origin or not destination or origin.lower() == destination.lower()) and route_match:
        o_cand = _clean_route_endpoint(route_match.group(1))
        d_cand = _clean_route_endpoint(route_match.group(2))
        if o_cand and d_cand and o_cand.lower() != d_cand.lower():
            origin, destination = o_cand, d_cand

    if not origin:
        origin = _clean_route_endpoint(entity_map.get("origin city", "").strip())
    if not destination:
        destination = _clean_route_endpoint(entity_map.get("destination city", "").strip())

    if not origin or not destination or origin.lower() == destination.lower():
        city_entities = [
            _clean_route_endpoint(ent.get("text", "").strip())
            for ent in entities
            if ent.get("label", "").lower() in {"origin city", "destination city"} and ent.get("text", "").strip()
        ]
        dedup_cities: list[str] = []
        for c in city_entities:
            if c and c not in dedup_cities:
                dedup_cities.append(c)
        if len(dedup_cities) >= 2:
            origin = dedup_cities[0]
            destination = dedup_cities[1]

    if not origin or not destination or origin.lower() == destination.lower():
        alias_hits: list[str] = []
        for m in re.finditer(r"\b[A-Za-z]+(?:\s+[A-Za-z]+)?\b", route_scan_text):
            low_phrase = m.group(0).lower()
            if low_phrase in CITY_ALIASES:
                disp = CANONICAL_CITY_DISPLAY.get(CITY_ALIASES[low_phrase], CITY_ALIASES[low_phrase].title())
                if disp not in alias_hits:
                    alias_hits.append(disp)
        if len(alias_hits) >= 2:
            origin = origin or alias_hits[0]
            destination = destination or alias_hits[1]

    origin = origin or "Pune"
    destination = destination or "Hyderabad"

    # Broker / Transport company (prefer Groq English transliteration; fallback to GLiNER/regex)
    groq_broker = str(g.get("broker_name") or "").strip()
    if groq_broker.lower() in {"", "unknown", "none", "n/a", "na", "null", "whatsapp broker", "broker"}:
        groq_broker = ""
    broker = groq_broker or entity_map.get("broker or transport company", "").strip()
    if broker.lower() in {"broker", "transport", "company", "contact", "call", "agent"}:
        broker = ""
    if not broker:
        broker_match = re.search(
            r"\b([A-Z][A-Za-z&]+(?:\s+[A-Z][A-Za-z&]+){0,3}\s+(?:Transport|Logistics|Freight|Roadlines|Carriers|Cargo|Movers))\b",
            parse_text,
        )
        broker = broker_match.group(1).strip() if broker_match else "WhatsApp Broker"

    # Truck model & body type extraction
    groq_model_raw = str(g.get("truck_model") or "").strip()
    groq_truck = str(g.get("truck_type") or "").strip()
    requested_model = _canonical_truck_model(
        " ".join(x for x in (groq_model_raw, groq_truck, parse_text, raw_text) if x)
    )

    truck_candidate = groq_truck or entity_map.get("truck type", "").strip()
    if requested_model and (not truck_candidate or _canonical_truck_model(truck_candidate) == requested_model):
        truck_candidate = TRUCK_MODEL_PRESETS[requested_model]["truck_type"]

    has_truck_spec = bool(
        truck_candidate
        and truck_candidate.lower() not in {"truck", "vehicle", "gaadi", "lorry", "load"}
        and re.search(r"\d|open|container|closed|trailer|bulker|tyre|wheeler|tarpaulin|bulk|fmcg|pharma|e-?commerce", truck_candidate, flags=re.I)
    )
    truck_type = truck_candidate if has_truck_spec else ""
    if not truck_type:
        truck_match = re.search(
            r"\b(\d{1,2}\s*(?:-\s*)?(?:Tyre|Wheeler)(?:\s*(?:Open|Closed))?|\d{2}\s*ft\s*(?:Container|Closed|Open|MXL|SXL|Trailer)|\d{1,2}\s*T(?:on)?(?:\s*(?:Open|Container|Closed|Trailer|Bulker))?|Closed\s*Container|Container|Tarpaulin|FMCG|Pharma|E-?commerce|Bulk\s*Load)\b",
            parse_text,
            flags=re.I,
        )
        if truck_match:
            truck_type = truck_match.group(1).strip()
        elif requested_model:
            truck_type = TRUCK_MODEL_PRESETS[requested_model]["truck_type"]
        else:
            truck_type = "10-Tyre Open"

    # Tonnage (float)
    tonnage = 0.0
    try:
        if g.get("tonnage") is not None and float(g.get("tonnage") or 0) > 0:
            tonnage = round(float(g["tonnage"]), 2)
    except (TypeError, ValueError):
        tonnage = 0.0
    if tonnage <= 0:
        ton_match = re.search(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:T\b|MT\b|Ton(?:s|ne|nes)?\b)", parse_text + " " + truck_type, flags=re.I)
        if ton_match:
            tonnage = round(float(ton_match.group(1)), 2)

    # Deadhead km (exact km mentioned, default 0)
    deadhead_km = overrides.get("deadhead_km")
    if deadhead_km is None:
        if g and g.get("deadhead_km") is not None:
            try:
                deadhead_km = max(0, int(round(float(g.get("deadhead_km") or 0))))
            except (TypeError, ValueError):
                deadhead_km = 0
        else:
            dh_source = entity_map.get("deadhead distance", "") + " " + parse_text
            dh_match = re.search(
                r"(?:deadhead|khali|empty|pickup)[^0-9]{0,24}(\d{1,3})\s*km|\b(\d{1,3})\s*km\s*(?:deadhead|khali|empty|door|pickup)",
                dh_source,
                flags=re.I,
            )
            deadhead_km = int(dh_match.group(1) or dh_match.group(2)) if dh_match else 0

    # Payment days & terms
    payment_days = overrides.get("payment_days")
    groq_pay_terms = str(g.get("payment_terms") or "").strip()
    payment_entities = [
        ent.get("text", "").strip()
        for ent in entities
        if ent.get("label", "").lower() == "payment terms" and ent.get("text", "").strip()
    ]
    meaningful_pay = [
        p
        for p in payment_entities
        if re.search(r"\d|cash|upi|credit|advance|adv|day|din|spot|pod|lr", p, flags=re.I)
        and p.lower() not in {"payment", "pay", "terms", "payment terms"}
    ]
    payment_terms = groq_pay_terms or " ".join(meaningful_pay).strip()
    if payment_days is None:
        pay_source = (payment_terms + " " + parse_text + " " + raw_text).lower()
        days_match = re.search(r"(\d{1,2})\s*(?:days?\b|d\b|din\b|ದಿನ|दिन|दिवस|రోజు)", pay_source)
        if days_match:
            payment_days = int(days_match.group(1))
        elif any(tok in pay_source for tok in ("cash", "upi", "advance", "adv", "spot", "same day", "turant")):
            payment_days = 2
        else:
            payment_days = 7
    if not payment_terms:
        payment_terms = "2-day cash / UPI" if payment_days <= 2 else f"{payment_days}-day credit"
    elif payment_days > 2 and not re.search(r"\d", payment_terms):
        payment_terms = f"{payment_days}-day {payment_terms}"

    # Dynamic route distance & toll lookup (table -> Groq estimated_distance_km -> safe fallback)
    groq_est_dist: int | None = None
    try:
        if g.get("estimated_distance_km") and int(round(float(g["estimated_distance_km"]))) >= 30:
            groq_est_dist = int(round(float(g["estimated_distance_km"])))
    except (TypeError, ValueError):
        groq_est_dist = None

    distance_km = overrides.get("distance_km")
    if distance_km is None:
        distance_km, estimated_toll_inr = _lookup_route_info(
            origin,
            destination,
            parse_text,
            estimated_distance_km=groq_est_dist,
        )
    else:
        estimated_toll_inr = _lookup_route_toll(origin, destination, parse_text)

    # Optional phone (supports 10 digits or 5+5 spaced/hyphenated)
    phone_match = re.search(r"(?:\+?91[\s-]?)?([6-9]\d{4})[\s-]?(\d{5})\b", parse_text)
    phone = f"+91{phone_match.group(1)}{phone_match.group(2)}" if phone_match else ""

    # Broker memory lookup (reloading disk file if modified)
    broker_mem = _lookup_persisted_broker_memory(broker)
    if broker_mem:
        payment_days = int(broker_mem.get("avg_pay_days", payment_days))
        if broker_mem.get("note"):
            payment_terms = f"{broker_mem['tag']} ({payment_days}d) • {broker_mem['note']}"

    # Active truck baseline for immediate counter-offer & route hisab computation
    active_mileage = 4.0
    active_floor = 18.0
    active_model = None
    active_body = truck_type
    profile = FLEET_SESSION.get("profile")
    active_tid = FLEET_SESSION.get("active_truck_id")
    if profile and profile.get("trucks"):
        sel_truck = next((t for t in profile["trucks"] if t["id"] == active_tid), profile["trucks"][0])
        active_mileage = float(sel_truck.get("mileage") or 4.0)
        active_floor = float(sel_truck.get("min_margin_km") or 18.0)
        active_model = sel_truck.get("model_name")
        active_body = sel_truck.get("truck_type")

    diesel_info = get_live_or_verified_diesel_rate(origin)
    route_toll_inr, axle_class, is_verified_toll = calculate_axle_toll_inr(
        origin,
        destination,
        distance_km,
        model_name=active_model,
        truck_type=active_body,
    )
    route_bhatta_inr, trip_days = calculate_route_bhatta_inr(distance_km)

    margin_preview = calculate_margin(
        gross_rate_inr=gross_rate,
        distance_km=distance_km,
        deadhead_km=deadhead_km,
        mileage=active_mileage,
        diesel_rate=diesel_info["diesel_rate"],
        toll_inr=route_toll_inr,
        bhatta_inr=route_bhatta_inr,
        min_margin_km=active_floor,
    )
    eta_info = compute_eta_and_no_entry(distance_km, destination)

    next_id = f"L{len(LOADS) + 1}"
    return {
        "id": next_id,
        "broker_name": broker,
        "origin": origin,
        "destination": destination,
        "truck_type": truck_type,
        "truck_model": requested_model,
        "tonnage": tonnage,
        "gross_rate_inr": gross_rate,
        "distance_km": distance_km,
        "estimated_toll_inr": route_toll_inr,
        "hisab_defaults": {
            "diesel_rate": diesel_info["diesel_rate"],
            "diesel_source": diesel_info["source"],
            "toll_inr": route_toll_inr,
            "axle_class": axle_class,
            "verified_toll": is_verified_toll,
            "bhatta_inr": route_bhatta_inr,
            "trip_days": trip_days,
        },
        "deadhead_km": deadhead_km,
        "payment_days": payment_days,
        "payment_terms": payment_terms,
        "phone": phone,
        "raw_text": raw_text.strip(),
        "raw_whatsapp": raw_text.strip(),
        "normalized_text": parse_text if parse_text != _clean_whatsapp_text(raw_text) else "",
        "detected_language": detected_language,
        "source": source,
        "parse_status": parse_status,
        "broker_memory": broker_mem,
        "eta_hours": eta_info["eta_hours"],
        "eta_arrival_time": eta_info["eta_arrival_time"],
        "eta_arrival_iso": eta_info["eta_arrival_iso"],
        "no_entry_warning": eta_info["no_entry_warning"],
        "counter_offer_bhaada": margin_preview["counter_offer_bhaada"],
        "booked": False,
        "entities": entities,
    }


def run_gliner_extraction(raw_text: str) -> tuple[list[dict[str, Any]], bool, str, str, dict[str, Any] | None, bool]:
    """Run Groq JSON normalizer + SIE GLiNER v2.1 extraction so Judge's X-Ray and parser both stay live."""
    groq_data, groq_live = run_groq_json_normalizer(raw_text)
    if groq_live and groq_data:
        detected_language = str(groq_data.get("language") or _detect_script_language_fallback(raw_text)).strip()
        normalized_text = str(groq_data.get("normalized_text") or "").strip() or _clean_whatsapp_text(raw_text)
    else:
        detected_language, normalized_text = _detect_indic_and_normalize(raw_text)

    gliner_input = (normalized_text or _clean_whatsapp_text(raw_text) or raw_text).strip()[:2500]
    client = get_sie_client()
    if client is None or len(gliner_input) < 3:
        return [], False, detected_language, normalized_text, groq_data, groq_live

    t0 = time.perf_counter()
    try:
        res = client.extract(
            EXTRACT_MODEL,
            {"text": gliner_input},
            labels=GLINER_LABELS,
            options={"threshold": 0.3},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        _record_sie_call("GLiNER", res, latency_ms, fallback_usd=0.0002)
        return _extract_entities_from_sie(res), True, detected_language, normalized_text, groq_data, groq_live
    except Exception as exc:
        logger.warning("SIE GLiNER extract failed, falling back to regex parser: %s", exc)
        return [], False, detected_language, normalized_text, groq_data, groq_live


def _run_gliner_extraction(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Backward-compatible wrapper returning (entities, gliner_live)."""
    entities, gliner_live, _, _, _, _ = run_gliner_extraction(raw_text)
    return entities, gliner_live


def _lookup_persisted_broker_memory(broker_name: str) -> dict[str, Any] | None:
    """Look up broker rating in persisted broker_memory.json / BROKER_MEMORY by normalized name."""
    key = _normalize_broker_key(broker_name)
    if not key:
        return None
    if BROKER_MEMORY_FILE.exists():
        disk_mem = _load_broker_memory_from_disk()
        BROKER_MEMORY.update(disk_mem)
    entry = BROKER_MEMORY.get(key)
    return dict(entry) if entry else None


def _get_broker_memory(broker_name: str, default_days: int) -> dict[str, Any]:
    """Retrieve or initialize payment history (never auto-marking unrated brokers as Avoid)."""
    key = _normalize_broker_key(broker_name)
    if key not in BROKER_MEMORY:
        tag = "Fast Pay" if default_days <= 2 else "Delayed"
        BROKER_MEMORY[key] = {
            "broker_name": broker_name.strip(),
            "tag": tag,
            "avg_pay_days": default_days,
            "note": "",
            "trust_status": _tag_to_trust_status(tag),
            "trips": 1,
        }
    return BROKER_MEMORY[key]


def _upsert_load(new_load: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Update matching load in place if same raw_whatsapp or (broker, origin, dest, rate) exists."""
    new_raw = (new_load.get("raw_whatsapp") or new_load.get("raw_text") or "").strip().lower()
    new_sig = (
        new_load.get("broker_name", "").strip().lower(),
        _normalize_city_name(new_load.get("origin", "")),
        _normalize_city_name(new_load.get("destination", "")),
        int(new_load.get("gross_rate_inr", 0)),
    )
    for existing in LOADS:
        ex_raw = (existing.get("raw_whatsapp") or existing.get("raw_text") or "").strip().lower()
        ex_sig = (
            existing.get("broker_name", "").strip().lower(),
            _normalize_city_name(existing.get("origin", "")),
            _normalize_city_name(existing.get("destination", "")),
            int(existing.get("gross_rate_inr", 0)),
        )
        if (new_raw and ex_raw == new_raw) or ex_sig == new_sig:
            preserved_id = existing["id"]
            existing.update(new_load)
            existing["id"] = preserved_id
            return existing, True

    LOADS.append(new_load)
    return new_load, False


def _ensure_corridor_loads(settings: OwnerSettings) -> list[dict[str, Any]]:
    """Filter loads by selected truck's current origin city and seed custom corridors if empty."""
    req_orig = _normalize_city_name(settings.origin)
    req_dest = _normalize_city_name(settings.destination)

    matching: list[dict[str, Any]] = []
    for load in LOADS:
        if settings.pinned_load_id and load.get("id") == settings.pinned_load_id:
            matching.append(load)
            continue
        load_orig = _normalize_city_name(load["origin"])
        load_dest = _normalize_city_name(load["destination"])
        if load.get("user_ingested"):
            if not req_orig or load_orig == req_orig or req_orig in load["origin"].lower():
                matching.append(load)
            continue
        if load_orig == req_orig and (load_dest == req_dest or req_orig == req_dest):
            matching.append(load)

    if not matching and req_orig and req_dest and req_orig != req_dest:
        dist = _lookup_route_distance(settings.origin, settings.destination)
        base_kharcha = ((dist + 14) / settings.mileage) * settings.diesel_rate + settings.toll_inr + settings.bhatta_inr
        green_rate = int(round((base_kharcha + (settings.min_margin_km + 3.5) * dist) / 100.0) * 100)
        yellow_rate = int(round((base_kharcha + max(8.0, settings.min_margin_km - 3.0) * dist) / 100.0) * 100)
        red_rate = int(round((green_rate + 1800) / 100.0) * 100)
        tag = f"C{len(LOADS) + 1}"
        synthetic = [
            {
                "id": f"{tag}A",
                "broker_name": f"{settings.origin.title()} Express Carriers",
                "origin": settings.origin.title(),
                "destination": settings.destination.title(),
                "truck_type": settings.truck_type,
                "gross_rate_inr": green_rate,
                "distance_km": dist,
                "deadhead_km": 14,
                "payment_days": 2,
                "payment_terms": "2-day cash / UPI",
                "phone": "+919822088101",
                "raw_text": f"{settings.origin} se {settings.destination} {settings.truck_type} ready. Bhaada Rs {green_rate:,}/-, 14km pickup, 2 days UPI.",
                "raw_whatsapp": f"{settings.origin} se {settings.destination} {settings.truck_type} ready. Bhaada Rs {green_rate:,}/-, 14km pickup, 2 days UPI.",
                "normalized_text": "",
                "detected_language": "Hinglish",
                "source": "WhatsApp Feed",
                "booked": False,
                "entities": [],
            },
            {
                "id": f"{tag}B",
                "broker_name": f"{settings.destination.title()} Freight Links",
                "origin": settings.origin.title(),
                "destination": settings.destination.title(),
                "truck_type": settings.truck_type,
                "gross_rate_inr": yellow_rate,
                "distance_km": dist,
                "deadhead_km": 12,
                "payment_days": 7,
                "payment_terms": "7-day credit",
                "phone": "+919823088102",
                "raw_text": f"{settings.origin} to {settings.destination} {settings.truck_type} return load. Rate Rs {yellow_rate:,}/-, 12km pickup, 7 days pay.",
                "raw_whatsapp": f"{settings.origin} to {settings.destination} {settings.truck_type} return load. Rate Rs {yellow_rate:,}/-, 12km pickup, 7 days pay.",
                "normalized_text": "",
                "detected_language": "Hinglish",
                "source": "WhatsApp Feed",
                "booked": False,
                "entities": [],
            },
            {
                "id": f"{tag}C",
                "broker_name": "Shree Balaji Logistics",
                "origin": settings.origin.title(),
                "destination": settings.destination.title(),
                "truck_type": settings.truck_type,
                "gross_rate_inr": red_rate,
                "distance_km": dist,
                "deadhead_km": 72,
                "payment_days": 36,
                "payment_terms": "36-day credit",
                "phone": "+919890088103",
                "raw_text": f"{settings.origin} to {settings.destination} {settings.truck_type} Rs {red_rate:,}/-! 72km khali deadhead aur 36 days credit.",
                "raw_whatsapp": f"{settings.origin} to {settings.destination} {settings.truck_type} Rs {red_rate:,}/-! 72km khali deadhead aur 36 days credit.",
                "normalized_text": "",
                "detected_language": "Hinglish",
                "source": "WhatsApp Feed",
                "booked": False,
                "entities": [],
            },
        ]
        LOADS.extend(synthetic)
        matching.extend(synthetic)
    return matching


def _evaluate_and_rerank(settings: OwnerSettings) -> dict[str, Any]:
    """Calculate margins, classify active corridor loads, and rerank with SIE BGE-Reranker-v2-m3."""
    active_loads = _ensure_corridor_loads(settings)
    evaluated: list[dict[str, Any]] = []
    for load in active_loads:
        broker_mem = _get_broker_memory(load["broker_name"], load["payment_days"])
        effective_pay_days = (
            broker_mem["avg_pay_days"]
            if broker_mem.get("updated_by_user") or broker_mem["trust_status"] == "risky"
            else load["payment_days"]
        )
        margin = calculate_margin(
            gross_rate_inr=load["gross_rate_inr"],
            distance_km=load["distance_km"],
            deadhead_km=load["deadhead_km"],
            mileage=settings.mileage,
            diesel_rate=settings.diesel_rate,
            toll_inr=settings.toll_inr,
            bhatta_inr=settings.bhatta_inr,
            min_margin_km=settings.min_margin_km,
        )
        selected_truck_model = None
        sess_profile = FLEET_SESSION.get("profile")
        if sess_profile and sess_profile.get("trucks"):
            act_tid = FLEET_SESSION.get("active_truck_id")
            act_t = next((t for t in sess_profile["trucks"] if t["id"] == act_tid), None)
            if act_t and _normalize_body_subtype(act_t.get("truck_type")) == _normalize_body_subtype(settings.truck_type):
                selected_truck_model = act_t.get("model_name")

        load_tonnage = _infer_load_tonnage(load)
        verdict = classify_load(
            margin=margin,
            deadhead_km=load["deadhead_km"],
            payment_days=effective_pay_days,
            min_margin_km=settings.min_margin_km,
            load_truck_type=load["truck_type"],
            selected_truck_type=settings.truck_type,
            broker_tag=broker_mem.get("tag"),
            broker_name=broker_mem.get("broker_name") or load["broker_name"],
            load_tonnage=load_tonnage,
            max_payload_tons=settings.max_payload_tons,
            load_truck_model=load.get("truck_model"),
            selected_truck_model=selected_truck_model,
        )
        if broker_mem.get("updated_by_user"):
            if broker_mem["trust_status"] == "risky":
                verdict["reasons"].insert(
                    0,
                    f"Broker Memory: {broker_mem['broker_name']} avg {broker_mem['avg_pay_days']}d payment delay (Flagged Risk)",
                )
            elif broker_mem["trust_status"] == "trusted" and verdict["status"] == "GREEN":
                verdict["reasons"].insert(
                    0,
                    f"Broker Memory: Paid on time (avg {broker_mem['avg_pay_days']}d, Trusted)",
                )
        eta_info = compute_eta_and_no_entry(load["distance_km"], load["destination"])
        evaluated.append(
            {
                **load,
                "payment_days": effective_pay_days,
                "broker_memory": dict(broker_mem),
                "margin": margin,
                "counter_offer_bhaada": margin["counter_offer_bhaada"],
                "eta_hours": eta_info["eta_hours"],
                "eta_arrival_time": eta_info["eta_arrival_time"],
                "eta_arrival_iso": eta_info["eta_arrival_iso"],
                "no_entry_warning": eta_info["no_entry_warning"],
                "verdict": verdict,
                "sie_score": None,
                "sie_rank": None,
                "rank": None,
            }
        )

    client = get_sie_client()
    rerank_mode = "fallback"
    rerank_latency_ms = 0.0

    if client is not None and evaluated:
        query_item = {
            "text": (
                f"Best safe return load {settings.origin} to {settings.destination} for {settings.truck_type} "
                f"with asli bachat >= Rs {settings.min_margin_km}/km, low deadhead km, and fast cash payment"
            )
        }
        candidate_items = [
            {
                "id": item["id"],
                "text": (
                    f"{item['verdict']['status']} {item['verdict']['banner']} | "
                    f"{item['broker_name']} | {item['origin']} to {item['destination']} | "
                    f"Bhaada Rs {item['gross_rate_inr']} | Asli Bachat Rs {int(item['margin']['asli_bachat'])} "
                    f"(Rs {item['margin']['bachat_per_km']}/km) | Deadhead {item['deadhead_km']} km | "
                    f"Payment {item['payment_terms']} ({item['payment_days']} days)"
                ),
            }
            for item in evaluated
        ]
        global _active_reranker_model
        t0 = time.perf_counter()
        try:
            try:
                score_res = client.score(_active_reranker_model, query_item, candidate_items)
            except Exception as primary_exc:
                if _active_reranker_model == RERANKER_MODEL and "not found" in str(primary_exc).lower():
                    logger.info(
                        "Primary reranker %s unavailable on host, switching to %s",
                        RERANKER_MODEL,
                        RERANKER_FALLBACK_MODEL,
                    )
                    _active_reranker_model = RERANKER_FALLBACK_MODEL
                    score_res = client.score(_active_reranker_model, query_item, candidate_items)
                else:
                    raise
            rerank_latency_ms = (time.perf_counter() - t0) * 1000.0
            _record_sie_call("BGE-Reranker", score_res, rerank_latency_ms, fallback_usd=0.00025)

            score_by_id = {
                entry["item_id"]: round(float(entry["score"]), 4)
                for entry in score_res.get("scores", [])
            }
            for item in evaluated:
                if item["id"] in score_by_id:
                    item["sie_score"] = score_by_id[item["id"]]

            evaluated.sort(
                key=lambda x: (
                    x["verdict"]["priority"],
                    -x["margin"]["bachat_per_km"] if x["verdict"]["status"] == "GREEN" else 0.0,
                    -(x["sie_score"] if x["sie_score"] is not None else -999.0),
                    -x["margin"]["bachat_per_km"],
                )
            )
            for idx, item in enumerate(evaluated):
                item["rank"] = idx + 1
                item["sie_rank"] = idx
            rerank_mode = "sie_live"
        except Exception as exc:
            logger.warning("SIE BGE-Reranker failed, using deterministic fallback sort: %s", exc)

    if rerank_mode == "fallback":
        evaluated.sort(
            key=lambda x: (
                x["verdict"]["priority"],
                -x["margin"]["bachat_per_km"],
                x["deadhead_km"],
                x["payment_days"],
            )
        )
        for idx, item in enumerate(evaluated):
            # Deterministic transparency score when SIE key is absent
            heuristic = max(0.05, min(0.99, 0.85 - item["verdict"]["priority"] * 0.32 + item["margin"]["bachat_per_km"] / 100.0))
            item["sie_score"] = round(heuristic, 4)
            item["rank"] = idx + 1
            item["sie_rank"] = idx

    TELEMETRY["rerank_mode"] = rerank_mode
    if rerank_latency_ms > 0:
        TELEMETRY["last_latency_ms"] = round(rerank_latency_ms, 1)

    chain = [
        {"name": "GLM-OCR", "status": "active" if TELEMETRY["model_calls"]["GLM-OCR"] > 0 else ("ready" if client else "standby")},
        {"name": "GLiNER", "status": "active" if TELEMETRY["model_calls"]["GLiNER"] > 0 else ("ready" if client else "regex-fallback")},
        {"name": "BGE-Reranker", "status": "active" if rerank_mode == "sie_live" else "fallback"},
        {"name": "Groq", "status": "active" if TELEMETRY["model_calls"]["Groq"] > 0 else ("ready" if get_groq_client() else "template-fallback")},
    ]
    TELEMETRY["last_chain"] = chain

    return {
        "loads": evaluated,
        "telemetry": TELEMETRY,
        "settings": settings.model_dump(),
    }


app = FastAPI(title="FreightWay", version="1.0.0")


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-file mobile-first frontend."""
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/diesel-price")
def get_diesel_price(city: str = "Pune") -> dict[str, Any]:
    """Return today's 6 AM IST / 24h cached diesel price for city with verified state-wise fallback."""
    return get_live_or_verified_diesel_rate(city)


@app.get("/api/hisab/defaults")
def get_hisab_defaults(
    origin: str = "Pune",
    destination: str = "Hyderabad",
    distance_km: float | None = None,
    model_name: str | None = None,
    truck_type: str | None = None,
) -> dict[str, Any]:
    """Return auto-calculated Diesel, axle-based FASTag Toll, and Bhatta for route + truck."""
    dist = float(distance_km) if distance_km and distance_km > 0 else float(_lookup_route_distance(origin, destination))
    diesel_info = get_live_or_verified_diesel_rate(origin)
    toll_inr, axle_class, verified_toll = calculate_axle_toll_inr(
        origin, destination, dist, model_name=model_name, truck_type=truck_type
    )
    bhatta_inr, trip_days = calculate_route_bhatta_inr(dist)
    return {
        "origin": origin,
        "destination": destination,
        "distance_km": int(round(dist)),
        "diesel_rate": diesel_info["diesel_rate"],
        "diesel_source": diesel_info["source"],
        "state": diesel_info["state"],
        "toll_inr": toll_inr,
        "axle_class": axle_class,
        "verified_toll": verified_toll,
        "bhatta_inr": bhatta_inr,
        "trip_days": trip_days,
    }


@app.post("/api/loads")
def get_ranked_loads(settings: OwnerSettings = Body(default_factory=OwnerSettings)) -> dict[str, Any]:
    """Calculate margins, classify loads, rerank with BGE-Reranker, and return telemetry."""
    return _evaluate_and_rerank(settings)


def _auto_switch_truck_for_load(load: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Switch active fleet truck if current truck doesn't match load model/body and another fleet truck does."""
    profile = FLEET_SESSION.get("profile")
    trucks = (profile or {}).get("trucks") or []
    if not trucks:
        return None, False

    req_model = _canonical_truck_model(load.get("truck_model") or "")
    req_body = str(load.get("truck_type") or "")
    load_tonnage = _infer_load_tonnage(load)
    load_origin = str(load.get("origin") or "")

    active_id = FLEET_SESSION.get("active_truck_id") or trucks[0]["id"]
    active_truck = next((t for t in trucks if t["id"] == active_id), trucks[0])

    has_exact_model_in_fleet = bool(
        req_model and any(_canonical_truck_model(t.get("model_name")) == req_model for t in trucks)
    )

    def _matches_truck(t: dict[str, Any]) -> bool:
        t_model = _canonical_truck_model(t.get("model_name") or "")
        t_body = str(t.get("truck_type") or "")
        if req_model and has_exact_model_in_fleet:
            return t_model == req_model
        return _trucks_compatible(req_body, t_body, load_truck_model=req_model, selected_truck_model=t.get("model_name"))

    candidates = [(idx, t) for idx, t in enumerate(trucks) if _matches_truck(t)]
    if not candidates:
        return None, False

    active_matches = _matches_truck(active_truck)
    active_payload_fits = load_tonnage <= 0 or float(active_truck.get("max_payload_tons") or 17.5) >= load_tonnage
    non_overload_candidates = [
        (idx, t)
        for idx, t in candidates
        if load_tonnage <= 0 or float(t.get("max_payload_tons") or 17.5) >= load_tonnage
    ]

    if active_matches and (active_payload_fits or not non_overload_candidates):
        return None, True

    pool = non_overload_candidates or candidates

    def _sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int, int]:
        idx, t = item
        t_payload = float(t.get("max_payload_tons") or 17.5)
        overload_rank = 0 if (load_tonnage <= 0 or t_payload >= load_tonnage) else 1
        status_val = str(t.get("status") or "EMPTY").upper()
        status_rank = 0 if status_val in {"AT_BASE", "EMPTY"} else (1 if status_val == "ON_TRIP" else 2)
        t_city = str(t.get("current_city") or t.get("current_empty_city") or t.get("base") or "")
        dist_rank = _estimate_city_distance_km(t_city, load_origin)
        model_rank = 0 if (req_model and _canonical_truck_model(t.get("model_name")) == req_model) else 1
        return (overload_rank, status_rank, dist_rank, model_rank, idx)

    pool.sort(key=_sort_key)
    best_truck = pool[0][1]
    if best_truck["id"] == active_truck["id"]:
        return None, True

    FLEET_SESSION["active_truck_id"] = best_truck["id"]
    diesel_info = get_live_or_verified_diesel_rate(load.get("origin"))
    route_toll_inr, axle_class, is_verified_toll = calculate_axle_toll_inr(
        load.get("origin") or "",
        load.get("destination") or "",
        load.get("distance_km") or 0,
        model_name=best_truck.get("model_name"),
        truck_type=best_truck.get("truck_type"),
    )
    route_bhatta_inr, trip_days = calculate_route_bhatta_inr(load.get("distance_km") or 0)
    load["estimated_toll_inr"] = route_toll_inr
    load["hisab_defaults"] = {
        "diesel_rate": diesel_info["diesel_rate"],
        "diesel_source": diesel_info["source"],
        "toll_inr": route_toll_inr,
        "axle_class": axle_class,
        "verified_toll": is_verified_toll,
        "bhatta_inr": route_bhatta_inr,
        "trip_days": trip_days,
    }
    recalc_margin = calculate_margin(
        gross_rate_inr=load["gross_rate_inr"],
        distance_km=load["distance_km"],
        deadhead_km=load["deadhead_km"],
        mileage=float(best_truck.get("mileage") or 4.0),
        diesel_rate=diesel_info["diesel_rate"],
        toll_inr=route_toll_inr,
        bhatta_inr=route_bhatta_inr,
        min_margin_km=float(best_truck.get("min_margin_km") or 18.0),
    )
    load["counter_offer_bhaada"] = recalc_margin["counter_offer_bhaada"]
    return best_truck, True


def _ingest_load_from_text(
    raw_text: str,
    source_label: str,
    overrides: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    """Shared SIE GLiNER + Groq JSON ingestion pipeline for text, screenshot OCR, and voice transcripts."""
    entities, gliner_live, detected_language, normalized_text, groq_data, groq_live = run_gliner_extraction(raw_text)
    parse_status = "SIE + Groq" if groq_live else "Fallback: GLiNER + Regex"
    source = (
        f"{source_label} (SIE + Groq)"
        if groq_live
        else (f"{source_label} (GLiNER)" if gliner_live else f"{source_label} (Regex)")
    )
    new_load = _parse_hinglish_load(
        raw_text=raw_text,
        entities=entities,
        source=source,
        overrides=overrides,
        normalized_text=normalized_text,
        detected_language=detected_language,
        groq_data=groq_data,
        parse_status=parse_status,
    )
    new_load["user_ingested"] = True
    saved_load, deduplicated = _upsert_load(new_load)
    auto_switched_truck, fleet_has_match = _auto_switch_truck_for_load(saved_load)
    return {
        "load": saved_load,
        "deduplicated": deduplicated,
        "auto_switched_truck": auto_switched_truck,
        "fleet_has_truck_match": fleet_has_match,
        "session": FLEET_SESSION if FLEET_SESSION.get("logged_in") else None,
        "entities": entities,
        "gliner_live": gliner_live,
        "groq_live": groq_live,
        "parse_status": parse_status,
        "detected_language": detected_language,
        "normalized_text": saved_load["normalized_text"],
        "regex_checked_rate": saved_load["gross_rate_inr"],
        "telemetry": TELEMETRY,
    }


@app.post("/api/ingest-text")
def ingest_text(payload: IngestTextRequest) -> dict[str, Any]:
    """Run Groq JSON normalizer + SIE GLiNER v2.1 + deterministic fallback checks and upsert load."""
    cleaned_input = _clean_whatsapp_text(payload.text)
    if len(cleaned_input) < 5:
        raise HTTPException(status_code=422, detail="WhatsApp message is too short or contains no readable load text.")
    try:
        return _ingest_load_from_text(
            payload.text,
            "WhatsApp Text",
            overrides={
                "distance_km": payload.distance_km,
                "deadhead_km": payload.deadhead_km,
                "payment_days": payload.payment_days,
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("WhatsApp text parsing failed: %s", exc)
        raise HTTPException(status_code=422, detail=f"Could not parse WhatsApp message: {exc}") from exc


@app.post("/api/ingest-image")
async def ingest_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run GLM-OCR on uploaded WhatsApp load screenshot, pipe into GLiNER + Groq, and append load."""
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    filename = (file.filename or "load.png").lower()
    content_type = (file.content_type or "").lower()
    if "png" in content_type or filename.endswith(".png"):
        img_format = "png"
    elif "webp" in content_type or filename.endswith(".webp"):
        img_format = "webp"
    else:
        img_format = "jpeg"

    client = get_sie_client()
    if client is None:
        raise HTTPException(
            status_code=400,
            detail="SIE_API_KEY is required in .env to run GLM-OCR on uploaded screenshots.",
        )

    t0 = time.perf_counter()
    try:
        ocr_res = client.extract(
            GLM_OCR_MODEL,
            {"images": [{"data": image_bytes, "format": img_format}]},
        )
        ocr_latency_ms = (time.perf_counter() - t0) * 1000.0
        _record_sie_call("GLM-OCR", ocr_res, ocr_latency_ms, fallback_usd=0.001)
        ocr_text = _extract_ocr_text_from_sie(ocr_res)
    except Exception as exc:
        logger.exception("GLM-OCR extraction failed")
        raise HTTPException(status_code=502, detail=f"GLM-OCR extraction failed: {exc}") from exc

    if not ocr_text:
        raise HTTPException(status_code=422, detail="GLM-OCR could not read text from this image.")

    result = _ingest_load_from_text(ocr_text, "Screenshot GLM-OCR")
    result["ocr_text"] = ocr_text
    return result


@app.post("/api/parse-voice")
async def parse_voice_note(file: UploadFile = File(...)) -> dict[str, Any]:
    """Transcribe WhatsApp voice note with Groq Whisper (whisper-large-v3-turbo) and parse load."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    filename = (file.filename or "voice.ogg").strip()
    ext = Path(filename).suffix.lower() or ".ogg"
    if ext not in ALLOWED_VOICE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(ALLOWED_VOICE_EXTENSIONS))}",
        )

    groq_client = get_groq_client()
    if groq_client is None:
        e = RuntimeError("GROQ_API_KEY is required in .env to transcribe voice notes.")
        print("GROQ ERROR:", e)
        raise HTTPException(status_code=400, detail=str(e))

    t0 = time.perf_counter()
    try:
        transcription = groq_client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=GROQ_WHISPER_MODEL,
            response_format="text",
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        TELEMETRY["total_groq_calls"] += 1
        TELEMETRY["model_calls"]["Groq"] += 1
        TELEMETRY["last_latency_ms"] = round(latency_ms, 1)
        transcript = (
            transcription
            if isinstance(transcription, str)
            else str(getattr(transcription, "text", transcription))
        ).strip()
    except Exception as exc:
        print("GROQ ERROR:", exc)
        logger.exception("Groq Whisper transcription failed")
        raise HTTPException(status_code=502, detail=f"Groq Whisper transcription failed: {exc}") from exc

    if len(_clean_whatsapp_text(transcript)) < 5 and len(transcript) < 5:
        raise HTTPException(status_code=422, detail="Could not transcribe readable load details from voice note.")

    result = _ingest_load_from_text(transcript, "WhatsApp Voice")
    result["transcript"] = transcript
    return result


@app.post("/api/negotiate")
def negotiate_load(payload: NegotiateRequest) -> dict[str, Any]:
    """Draft 2-line Hinglish WhatsApp counter-offer via Groq, simulate halfway counter, and re-audit."""
    load = next((item for item in LOADS if item["id"] == payload.load_id), None)
    if load is None:
        raise HTTPException(status_code=404, detail=f"Load '{payload.load_id}' not found.")

    current_margin = calculate_margin(
        gross_rate_inr=load["gross_rate_inr"],
        distance_km=load["distance_km"],
        deadhead_km=load["deadhead_km"],
        mileage=payload.mileage,
        diesel_rate=payload.diesel_rate,
        toll_inr=payload.toll_inr,
        bhatta_inr=payload.bhatta_inr,
        min_margin_km=payload.min_margin_km,
    )
    target_rate = max(load["gross_rate_inr"], current_margin["target_rate"])
    halfway_rate = int(round(((load["gross_rate_inr"] + target_rate) / 2.0) / 100.0) * 100)
    lang = load.get("detected_language") or "Hinglish"

    groq_client = get_groq_client()
    groq_live = False
    counter_message = ""
    broker_reply = ""

    if groq_client is not None:
        t0 = time.perf_counter()
        lang_instruction = (
            "Hinglish (Roman Hindi + English)"
            if lang.lower() == "hinglish"
            else f"{lang} (use natural {lang} script/style appropriate for WhatsApp truckers)"
        )
        prompt = (
            f"You are simulating a WhatsApp rate negotiation between an Indian truck fleet owner and broker '{load['broker_name']}'.\n"
            f"Route: {load['origin']} to {load['destination']} ({load['truck_type']}, {load['distance_km']} km, "
            f"{load['deadhead_km']} km pickup).\n"
            f"Broker's initial bhaada: Rs {load['gross_rate_inr']:,}.\n"
            f"Fleet owner's target bhaada: Rs {target_rate:,}.\n"
            f"Broker's halfway counter-offer: Rs {halfway_rate:,}.\n"
            f"Language requirement: Write BOTH messages strictly in {lang_instruction}.\n"
            "Return ONLY valid JSON with two keys:\n"
            "1. \"counter_message\": A short, polite 2-line WhatsApp counter-offer from the fleet owner quoting "
            f"Rs {target_rate:,}, mentioning diesel/toll expense and immediate truck availability.\n"
            "2. \"broker_reply\": A realistic 1-2 line reply from the broker saying market is tight and countering at "
            f"Rs {halfway_rate:,}."
        )
        try:
            completion = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.4,
                max_tokens=260,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            raw_json = (completion.choices[0].message.content or "").strip()
            parsed = json.loads(raw_json)
            counter_message = str(parsed.get("counter_message") or "").strip()
            broker_reply = str(parsed.get("broker_reply") or "").strip()
            TELEMETRY["total_groq_calls"] += 1
            TELEMETRY["model_calls"]["Groq"] += 1
            TELEMETRY["last_latency_ms"] = round(latency_ms, 1)
            groq_live = True
        except Exception as exc:
            logger.warning("Groq API call failed, using same-language template fallback: %s", exc)

    if not counter_message or not broker_reply:
        templates = {
            "kannada": (
                f"ನಮಸ್ಕಾರ {load['broker_name']} ಅವರೇ, {load['origin']} ಇಂದ {load['destination']} ({load['truck_type']}) ಗಾಡಿ ಈಗಲೇ ಲೋಡಿಂಗ್‌ಗೆ ಸಿದ್ಧವಾಗಿದೆ.\n"
                f"ಡೀಸೆಲ್ ಮತ್ತು ಟೋಲ್ ಖರ್ಚು ಜಾಸ್ತಿ ಆಗಿದೆ — ₹{target_rate:,} ಫೈನಲ್ ಮಾಡಿದರೆ ತಕ್ಷಣ ಗಾಡಿ ಕಳಿಸುತ್ತೇವೆ.",
                f"ಸರ್ ಮಾರ್ಕೆಟ್ ಸ್ವಲ್ಪ ಟೈಟ್ ಇದೆ, ₹{target_rate:,} ಕಷ್ಟ ಆಗುತ್ತೆ. ನೀವು ₹{halfway_rate:,} ಪಕ್ಕಾ ಮಾಡಿ, ಈಗಲೇ ಎಲ್‌ಆರ್ ಕಳಿಸುತ್ತೇನೆ."
            ),
            "hindi": (
                f"नमस्ते {load['broker_name']} जी, {load['origin']} से {load['destination']} ({load['truck_type']}) गाड़ी अभी खाली तैयार है।\n"
                f"डीजल और टोल खर्च बढ़ गया है — ₹{target_rate:,} फाइनल कर दीजिए तो तुरंत लोडिंग के लिए भेज देते हैं।",
                f"सर मार्केट थोड़ा टाइट चल रहा है, ₹{target_rate:,} मुश्किल है। आप ₹{halfway_rate:,} पक्का कर लो, अभी एलआर भेजता हूँ।"
            ),
            "marathi": (
                f"नमस्कार {load['broker_name']} साहेब, {load['origin']} ते {load['destination']} ({load['truck_type']}) गाडी लगेच लोडिंगसाठी तयार आहे.\n"
                f"डिझेल आणि टोल खर्च वाढला आहे — ₹{target_rate:,} फायनल केले तर आत्ताच गाडी पाठवतो.",
                f"सर मार्केट थोडं टाईट आहे, ₹{target_rate:,} कठीण आहे. तुम्ही ₹{halfway_rate:,} पक्के करा, लगेच एलआर पाठवतो."
            ),
            "telugu": (
                f"నమస్కారం {load['broker_name']} గారు, {load['origin']} నుండి {load['destination']} ({load['truck_type']}) లారీ లోడింగ్‌కు సిద్ధంగా ఉంది.\n"
                f"డీజిల్ మరియు టోల్ ఖర్చు ఎక్కువగా ఉంది — ₹{target_rate:,} ఫైనల్ చేస్తే వెంటనే పంపిస్తాము.",
                f"సార్ మార్కెట్ కొంచెం టైట్‌గా ఉంది, ₹{target_rate:,} కష్టం. మీరు ₹{halfway_rate:,} ఓకే చేయండి, వెంటనే ఎల్‌ఆర్ పంపిస్తాను."
            ),
            "english": (
                f"Hello {load['broker_name']}, our {load['truck_type']} truck is ready for immediate loading from {load['origin']} to {load['destination']}.\n"
                f"With current diesel and toll costs, please confirm ₹{target_rate:,} and we will dispatch right away.",
                f"Sir, market rates are tight right now so ₹{target_rate:,} is tough. Let's close at ₹{halfway_rate:,} and I will send the LR immediately."
            ),
        }
        default_pair = (
            f"Namaste {load['broker_name']} ji, {load['origin']} se {load['destination']} ({load['truck_type']}) "
            f"gaadi abhi khali ready hai.\n"
            f"Diesel aur toll kharcha zyada pad raha hai — ₹{target_rate:,} final kar dijiye toh turant loading bhej dete hain.",
            f"Sir market thoda tight chal raha hai, ₹{target_rate:,} mushkil hai. "
            f"Aap ₹{halfway_rate:,} pakka kar lo, abhi party se confirm karke LR bhejta hoon."
        )
        fb_counter, fb_reply = templates.get(lang.lower(), default_pair)
        counter_message = counter_message or fb_counter
        broker_reply = broker_reply or fb_reply

    reaudit_margin = calculate_margin(
        gross_rate_inr=halfway_rate,
        distance_km=load["distance_km"],
        deadhead_km=load["deadhead_km"],
        mileage=payload.mileage,
        diesel_rate=payload.diesel_rate,
        toll_inr=payload.toll_inr,
        bhatta_inr=payload.bhatta_inr,
        min_margin_km=payload.min_margin_km,
    )
    mem = _get_broker_memory(load["broker_name"], load["payment_days"])
    reaudit_verdict = classify_load(
        margin=reaudit_margin,
        deadhead_km=load["deadhead_km"],
        payment_days=load["payment_days"],
        min_margin_km=payload.min_margin_km,
        load_truck_type=load.get("truck_type"),
        selected_truck_type=None,
        broker_tag=mem.get("tag"),
        broker_name=load["broker_name"],
    )
    meets_floor = reaudit_margin["bachat_per_km"] >= payload.min_margin_km and reaudit_verdict["status"] == "GREEN"

    return {
        "load_id": load["id"],
        "broker_name": load["broker_name"],
        "detected_language": lang,
        "original_rate": load["gross_rate_inr"],
        "target_rate": target_rate,
        "counter_message": counter_message,
        "groq_live": groq_live,
        "broker_halfway_rate": halfway_rate,
        "broker_reply": broker_reply,
        "reaudit_margin": reaudit_margin,
        "reaudit_verdict": reaudit_verdict,
        "meets_floor": meets_floor,
        "telemetry": TELEMETRY,
    }


@app.post("/api/loads/{load_id}/book")
def book_load(load_id: str, payload: BookLoadRequest = Body(default_factory=BookLoadRequest)) -> dict[str, Any]:
    """Confirm booking a load and transition the active EMPTY truck to LOADED_RETURN."""
    load = next((item for item in LOADS if item["id"] == load_id), None)
    if load is None:
        raise HTTPException(status_code=404, detail=f"Load '{load_id}' not found.")

    if payload.accepted_rate_inr is not None:
        load["gross_rate_inr"] = payload.accepted_rate_inr
    load["booked"] = True

    profile = FLEET_SESSION.get("profile")
    target_truck_id = payload.truck_id or FLEET_SESSION.get("active_truck_id")
    if profile and target_truck_id:
        truck = next((t for t in profile["trucks"] if t["id"] == target_truck_id), None)
        if truck is not None:
            margin = calculate_margin(
                gross_rate_inr=load["gross_rate_inr"],
                distance_km=load["distance_km"],
                deadhead_km=load["deadhead_km"],
                mileage=payload.mileage or truck.get("mileage", 4.0),
                diesel_rate=payload.diesel_rate,
                toll_inr=payload.toll_inr,
                bhatta_inr=payload.bhatta_inr,
                min_margin_km=payload.min_margin_km or truck.get("min_margin_km", 18.0),
            )
            prev_status = (truck.get("status") or "EMPTY").upper()
            load_dest_primary = _extract_primary_city(load["destination"])
            home_base = profile["home_base_city"]
            is_heading_home = _normalize_city_name(load_dest_primary) == _normalize_city_name(home_base)
            trip_type = "outbound" if (prev_status == "AT_BASE" or not is_heading_home) else "return"
            earned_bachat = int(round(margin["asli_bachat"]))
            pending_pod = _compute_pending_pod_inr(
                load["gross_rate_inr"],
                load.get("payment_terms", ""),
                int(load.get("payment_days", 7)),
            )

            trip_record = {
                "trip_id": f"{truck['id']}:{load['id']}",
                "truck_id": truck["id"],
                "vehicle_number": truck["vehicle_number"],
                "load_id": load["id"],
                "broker_name": load["broker_name"],
                "origin": load["origin"],
                "destination": load["destination"],
                "trip_type": trip_type,
                "distance_km": int(round(load["distance_km"])),
                "gross_rate_inr": int(round(load["gross_rate_inr"])),
                "asli_bachat": earned_bachat,
                "pending_pod": pending_pod,
            }
            booked_trips = FLEET_SESSION.setdefault("booked_trips", [])
            existing_idx = next((i for i, t in enumerate(booked_trips) if t.get("trip_id") == trip_record["trip_id"]), None)
            if existing_idx is not None:
                booked_trips[existing_idx] = trip_record
            else:
                booked_trips.append(trip_record)
            _sync_fleet_kpis()

            truck["booked_load_id"] = load["id"]
            truck["booked_broker"] = load["broker_name"]
            truck["booked_bachat"] = earned_bachat
            truck["booked_rate_inr"] = load["gross_rate_inr"]

            if is_heading_home:
                truck["status"] = "LOADED_RETURN"
                truck["destination_city"] = home_base
                truck["outbound_broker"] = None
                truck["outbound_rate_inr"] = None
                truck["outbound_cargo"] = None
            else:
                truck["status"] = "ON_TRIP"
                truck["destination_city"] = load_dest_primary
                truck["current_city"] = load_dest_primary
                truck["current_empty_city"] = load_dest_primary
                truck["outbound_broker"] = load["broker_name"]
                truck["outbound_rate_inr"] = load["gross_rate_inr"]
                truck["outbound_cargo"] = load.get("truck_type")

    return {"status": "booked", "load": load, "session": FLEET_SESSION}


@app.post("/api/loads/{load_id}/payment-feedback")
def record_payment_feedback(load_id: str, payload: PaymentFeedbackRequest) -> dict[str, Any]:
    """Update Broker Payment Memory in-memory from post-trip 1-tap feedback."""
    load = next((item for item in LOADS if item["id"] == load_id), None)
    if load is None:
        raise HTTPException(status_code=404, detail=f"Load '{load_id}' not found.")

    mem = _get_broker_memory(load["broker_name"], load["payment_days"])
    if payload.outcome == "on_time":
        mem["tag"] = "Fast Pay"
        mem["avg_pay_days"] = 2
        mem["trust_status"] = "trusted"
        new_terms = "2-day verified on-time"
    else:
        mem["tag"] = "Avoid"
        mem["avg_pay_days"] = 34
        mem["trust_status"] = "risky"
        new_terms = "34-day avg delay (Flagged)"

    mem["trips"] = int(mem.get("trips", 1)) + 1
    mem["updated_by_user"] = True
    _save_broker_memory_to_disk()

    broker_key = _normalize_broker_key(load["broker_name"])
    for item in LOADS:
        if _normalize_broker_key(item["broker_name"]) == broker_key:
            item["payment_days"] = mem["avg_pay_days"]
            item["payment_terms"] = new_terms
            item["payment_feedback"] = payload.outcome
            item["broker_memory"] = dict(mem)

    return {"status": "updated", "broker_memory": mem, "outcome": payload.outcome}


@app.get("/api/brokers")
def list_brokers() -> dict[str, Any]:
    """Return persisted broker reputation memory entries from broker_memory.json."""
    BROKER_MEMORY.clear()
    BROKER_MEMORY.update(_load_broker_memory_from_disk())
    brokers = sorted(BROKER_MEMORY.values(), key=lambda x: x.get("broker_name", "").lower())
    return {"brokers": brokers, "count": len(brokers)}


@app.post("/api/brokers/rate")
def rate_broker(payload: RateBrokerRequest) -> dict[str, Any]:
    """Create or update a broker rating in broker_memory.json and sync active loads."""
    key = _normalize_broker_key(payload.broker_name)
    if not key:
        raise HTTPException(status_code=422, detail="Broker name is required.")

    default_days = 2 if payload.tag == "Fast Pay" else (35 if payload.tag == "Avoid" else 15)
    avg_days = int(payload.avg_pay_days) if payload.avg_pay_days is not None else default_days
    existing = BROKER_MEMORY.get(key, {})
    entry = {
        "broker_name": payload.broker_name.strip(),
        "tag": payload.tag,
        "avg_pay_days": avg_days,
        "note": payload.note.strip(),
        "trust_status": _tag_to_trust_status(payload.tag),
        "trips": int(existing.get("trips", 1)),
        "updated_by_user": True,
    }
    BROKER_MEMORY[key] = entry
    _save_broker_memory_to_disk()

    for item in LOADS:
        if _normalize_broker_key(item.get("broker_name", "")) == key:
            item["broker_memory"] = dict(entry)
            item["payment_days"] = avg_days
            if payload.note.strip():
                item["payment_terms"] = f"{payload.tag} ({avg_days}d) • {payload.note.strip()}"

    brokers = sorted(BROKER_MEMORY.values(), key=lambda x: x.get("broker_name", "").lower())
    return {"status": "saved", "broker": entry, "brokers": brokers}


@app.get("/api/fleet/session")
def get_fleet_session() -> dict[str, Any]:
    """Return current logged-in fleet profile and active truck."""
    return {
        **FLEET_SESSION,
        "demo_available": True,
    }


def _hydrate_truck_dict(t_dict: dict[str, Any], home_city: str, fallback_idx: int) -> dict[str, Any]:
    """Apply preset defaults and assign home base city on newly onboarded/added trucks."""
    preset = TRUCK_MODEL_PRESETS.get(t_dict.get("model_name") or "")
    if preset:
        t_dict["truck_type"] = t_dict.get("truck_type") or preset["truck_type"]
        t_dict["max_payload_tons"] = float(t_dict.get("max_payload_tons") or preset["max_payload_tons"])
        t_dict["mileage"] = float(t_dict.get("mileage") or preset["mileage"])
    else:
        t_dict["model_name"] = t_dict.get("model_name") or "Ashok Leyland AVTR 2820"
        t_dict["truck_type"] = t_dict.get("truck_type") or "10-Tyre Open"
        t_dict["max_payload_tons"] = float(t_dict.get("max_payload_tons") or 17.5)
        t_dict["mileage"] = float(t_dict.get("mileage") or 4.0)

    t_dict["id"] = t_dict.get("id") or f"T{fallback_idx}"
    t_dict["vehicle_number"] = str(t_dict.get("vehicle_number") or "").strip().upper()
    t_dict["base"] = home_city
    empty_city = (t_dict.get("current_empty_city") or t_dict.get("current_city") or home_city).strip()
    t_dict["current_empty_city"] = empty_city
    t_dict["current_city"] = (t_dict.get("current_city") or empty_city).strip()
    if not t_dict.get("status"):
        t_dict["status"] = (
            "AT_BASE" if _normalize_city_name(empty_city) == _normalize_city_name(home_city) else "EMPTY"
        )
    if t_dict["status"] == "EMPTY" and not t_dict.get("destination_city"):
        t_dict["destination_city"] = home_city
    return t_dict


@app.get("/api/truck-presets")
def get_truck_presets() -> dict[str, Any]:
    """Return the 4 real Indian truck model presets."""
    return {"presets": TRUCK_MODEL_PRESETS}


@app.post("/api/fleet/onboard")
def onboard_fleet(payload: FleetProfile) -> dict[str, Any]:
    """Save 2-step fleet owner onboarding profile into backend session."""
    home_city = payload.home_base_city.strip() or "Hyderabad"
    trucks = [_hydrate_truck_dict(t.model_dump(), home_city, idx + 1) for idx, t in enumerate(payload.trucks)]

    profile_dict = payload.model_dump()
    profile_dict["transport_name"] = (
        payload.transport_name.strip() or f"{payload.owner_name.strip()} Transport"
    )
    profile_dict["trucks"] = trucks

    active_id = payload.active_truck_id or trucks[0]["id"]
    if not any(t["id"] == active_id for t in trucks):
        active_id = trucks[0]["id"]

    FLEET_SESSION["logged_in"] = True
    FLEET_SESSION["profile"] = profile_dict
    FLEET_SESSION["active_truck_id"] = active_id
    if payload.booked_trips is not None:
        FLEET_SESSION["booked_trips"] = list(payload.booked_trips)
    else:
        FLEET_SESSION.setdefault("booked_trips", [])
    _sync_fleet_kpis()
    return FLEET_SESSION


@app.post("/api/fleet/add-truck")
def add_truck_to_fleet(payload: TruckProfile) -> dict[str, Any]:
    """Add a new truck with owner-entered registration number at the fleet's base city."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    home_city = profile.get("home_base_city") or "Hyderabad"
    trucks = profile.setdefault("trucks", [])
    t_dict = payload.model_dump()
    t_dict["id"] = t_dict.get("id") or f"T{len(trucks) + 1}_{int(time.time()) % 1000}"
    if not t_dict.get("current_empty_city"):
        t_dict["current_empty_city"] = home_city
    if not t_dict.get("current_city"):
        t_dict["current_city"] = home_city
    if not t_dict.get("status"):
        t_dict["status"] = "AT_BASE"
    hydrated = _hydrate_truck_dict(t_dict, home_city, len(trucks) + 1)
    trucks.append(hydrated)
    profile["fleet_size"] = len(trucks)
    FLEET_SESSION["active_truck_id"] = hydrated["id"]
    return {"status": "added", "truck": hydrated, "session": FLEET_SESSION}


@app.post("/api/fleet/demo-login")
def demo_login() -> dict[str, Any]:
    """1-Click Demo Login as Ramesh Transport (3 Trucks)."""
    FLEET_SESSION["logged_in"] = True
    FLEET_SESSION["profile"] = copy.deepcopy(DEMO_FLEET_PROFILE)
    FLEET_SESSION["active_truck_id"] = "T1"
    FLEET_SESSION["booked_trips"] = []
    _sync_fleet_kpis()
    return FLEET_SESSION


@app.post("/api/fleet/select-truck")
def select_truck(payload: SelectTruckRequest) -> dict[str, Any]:
    """Switch active truck and return updated route & settings."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    truck = next((t for t in profile["trucks"] if t["id"] == payload.truck_id), None)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"Truck '{payload.truck_id}' not found.")

    FLEET_SESSION["active_truck_id"] = truck["id"]
    return {
        "active_truck_id": truck["id"],
        "truck": truck,
        "route": {
            "origin": truck.get("current_city") or truck["current_empty_city"],
            "destination": profile["home_base_city"],
        },
        "session": FLEET_SESSION,
    }


@app.post("/api/fleet/update-truck-settings")
def update_truck_settings(payload: UpdateTruckSettingsRequest) -> dict[str, Any]:
    """Update mileage and min_margin_km on the selected truck only."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    target_id = payload.truck_id or FLEET_SESSION.get("active_truck_id")
    truck = next((t for t in profile["trucks"] if t["id"] == target_id), None)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"Truck '{target_id}' not found.")

    truck["mileage"] = round(float(payload.mileage), 2)
    truck["min_margin_km"] = round(float(payload.min_margin_km), 2)
    return {
        "status": "updated",
        "truck": truck,
        "session": FLEET_SESSION,
    }


@app.post("/api/fleet/dispatch")
def dispatch_truck(payload: DispatchTruckRequest) -> dict[str, Any]:
    """Send an AT_BASE truck to work -> ON_TRIP heading to destination_city."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    truck = next((t for t in profile["trucks"] if t["id"] == payload.truck_id), None)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"Truck '{payload.truck_id}' not found.")

    dest = payload.destination_city.strip()
    if len(dest) < 2:
        raise HTTPException(status_code=422, detail="Destination city is required.")
    broker = payload.outbound_broker.strip() if payload.outbound_broker and payload.outbound_broker.strip() else None
    cargo = payload.outbound_cargo.strip() if payload.outbound_cargo and payload.outbound_cargo.strip() else None

    truck["status"] = "ON_TRIP"
    truck["destination_city"] = dest
    truck["current_city"] = dest
    truck["current_empty_city"] = dest
    truck["outbound_broker"] = broker
    truck["outbound_rate_inr"] = int(payload.outbound_rate_inr) if payload.outbound_rate_inr else None
    truck["outbound_cargo"] = cargo
    truck["booked_load_id"] = None
    truck["booked_broker"] = None
    truck["booked_bachat"] = None
    truck["booked_rate_inr"] = None
    return {"status": "dispatched", "truck": truck, "session": FLEET_SESSION}


@app.post("/api/fleet/unload")
def unload_truck(payload: TruckActionRequest) -> dict[str, Any]:
    """Mark an ON_TRIP truck as unloaded -> EMPTY at destination & auto-select for return loads."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    truck = next((t for t in profile["trucks"] if t["id"] == payload.truck_id), None)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"Truck '{payload.truck_id}' not found.")

    city = truck.get("destination_city") or truck.get("current_city") or truck.get("current_empty_city") or "Pune"
    truck["status"] = "EMPTY"
    truck["current_city"] = city
    truck["current_empty_city"] = city
    truck["destination_city"] = profile["home_base_city"]
    truck["outbound_broker"] = None
    truck["outbound_rate_inr"] = None
    truck["outbound_cargo"] = None
    FLEET_SESSION["active_truck_id"] = truck["id"]
    return {
        "status": "unloaded",
        "truck": truck,
        "route": {"origin": city, "destination": profile["home_base_city"]},
        "session": FLEET_SESSION,
    }


@app.post("/api/fleet/reached-home")
def reached_home(payload: TruckActionRequest) -> dict[str, Any]:
    """Complete LOADED_RETURN trip -> add profit to Today's Fleet Bachat and reset to AT_BASE."""
    profile = FLEET_SESSION.get("profile")
    if not profile:
        raise HTTPException(status_code=400, detail="No fleet profile is logged in.")
    truck = next((t for t in profile["trucks"] if t["id"] == payload.truck_id), None)
    if truck is None:
        raise HTTPException(status_code=404, detail=f"Truck '{payload.truck_id}' not found.")

    earned = int(truck.get("booked_bachat") or 0)
    booked_id = truck.get("booked_load_id")
    booked_trips = FLEET_SESSION.setdefault("booked_trips", [])
    already_logged = any(
        t.get("truck_id") == truck["id"] and t.get("load_id") == booked_id
        for t in booked_trips
    ) if booked_id else False
    if not already_logged and earned != 0:
        booked_trips.append({
            "trip_id": f"{truck['id']}:{booked_id or 'return'}",
            "truck_id": truck["id"],
            "vehicle_number": truck["vehicle_number"],
            "load_id": booked_id,
            "broker_name": truck.get("booked_broker") or "Return Load",
            "origin": truck.get("current_city") or "",
            "destination": profile["home_base_city"],
            "trip_type": "return",
            "distance_km": 0,
            "gross_rate_inr": int(truck.get("booked_rate_inr") or 0),
            "asli_bachat": earned,
            "pending_pod": 0,
        })
    kpis = _sync_fleet_kpis()

    home = profile["home_base_city"]
    truck["status"] = "AT_BASE"
    truck["current_city"] = home
    truck["current_empty_city"] = home
    truck["destination_city"] = None
    truck["booked_load_id"] = None
    truck["booked_broker"] = None
    truck["booked_bachat"] = None
    truck["booked_rate_inr"] = None
    truck["outbound_broker"] = None
    truck["outbound_rate_inr"] = None
    truck["outbound_cargo"] = None
    return {
        "status": "reached_home",
        "earned_bachat": earned,
        "todays_fleet_bachat": kpis["todays_bachat"],
        "truck": truck,
        "session": FLEET_SESSION,
    }


@app.post("/api/fleet/logout")
def logout_fleet() -> dict[str, Any]:
    """Clear active fleet session."""
    FLEET_SESSION["logged_in"] = False
    FLEET_SESSION["profile"] = None
    FLEET_SESSION["active_truck_id"] = None
    FLEET_SESSION["booked_trips"] = []
    _sync_fleet_kpis()
    return FLEET_SESSION


@app.post("/api/reset")
def reset_loads() -> dict[str, Any]:
    """Restore the pre-loaded mock loads, broker memory, and demo fleet statuses."""
    LOADS.clear()
    LOADS.extend(copy.deepcopy(INITIAL_LOADS))
    BROKER_MEMORY.clear()
    BROKER_MEMORY.update(_load_broker_memory_from_disk())
    FLEET_SESSION["booked_trips"] = []
    _sync_fleet_kpis()
    if FLEET_SESSION.get("logged_in") and FLEET_SESSION.get("profile", {}).get("transport_name") == "Ramesh Transport":
        FLEET_SESSION["profile"] = copy.deepcopy(DEMO_FLEET_PROFILE)
        FLEET_SESSION["active_truck_id"] = "T1"
    return {"status": "reset", "count": len(LOADS), "session": FLEET_SESSION}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
