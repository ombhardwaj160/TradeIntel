"""
Groww-Inspired Design System and Styling for AI Trading Intelligence.
Provides clean, modern, retail-focused visual styling with both Light (default)
and Dark themes, reusable component templates, badges, and metric cards.
Ensures zero black rendering artifacts in Light theme and independent styling in Dark theme.
"""

def get_custom_css(theme: str = "light") -> str:
    """Returns CSS styles tailored for the selected theme."""
    is_dark = theme.lower() == "dark"
    
    if is_dark:
        bg_color = "#0f172a"
        card_bg = "#1e293b"
        card_border = "#334155"
        text_primary = "#f8fafc"
        text_secondary = "#94a3b8"
        accent_color = "#00d09c"
        pos_color = "#10b981"
        pos_bg = "rgba(16, 185, 129, 0.15)"
        neg_color = "#f43f5e"
        neg_bg = "rgba(244, 63, 94, 0.15)"
        banner_bg = "#1e293b"
        banner_border = "#f59e0b"
        chip_bg = "#334155"
        table_border = "#334155"
        input_bg = "#1e293b"
        input_border = "#475569"
        hover_bg = "#334155"
    else:
        bg_color = "#f8fafc"
        card_bg = "#ffffff"
        card_border = "#e2e8f0"
        text_primary = "#0f172a"
        text_secondary = "#64748b"
        accent_color = "#00b386"
        pos_color = "#00b386"
        pos_bg = "#e6f9f3"
        neg_color = "#eb5b3c"
        neg_bg = "#fdeeed"
        banner_bg = "#fffbeb"
        banner_border = "#f59e0b"
        chip_bg = "#f1f5f9"
        table_border = "#e2e8f0"
        input_bg = "#ffffff"
        input_border = "#cbd5e1"
        hover_bg = "#f1f5f9"

    return f"""
    <style>
    /* Global Reset & Base Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    
    /* Main View Container */
    .stApp, [data-testid="stAppViewContainer"], .main {{
        background-color: {bg_color} !important;
        color: {text_primary} !important;
    }}
    
    [data-testid="stHeader"] {{
        background-color: {bg_color} !important;
    }}
    
    /* Top Header Bar */
    .terminal-topbar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: {card_bg};
        border-bottom: 1px solid {card_border};
        padding: 10px 24px;
        margin: -4rem -4rem 1.5rem -4rem;
    }}
    
    /* Typography Utilities */
    .stock-title {{
        font-size: 1.4rem;
        font-weight: 700;
        color: {text_primary} !important;
    }}
    .stock-price {{
        font-size: 2rem;
        font-weight: 700;
        color: {text_primary} !important;
    }}
    .stock-symbol {{
        font-weight: 700;
        color: {text_primary} !important;
    }}
    
    /* Card Container */
    .groww-card {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 12px !important;
        padding: 18px 20px !important;
        margin-bottom: 16px !important;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04) !important;
        color: {text_primary} !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .groww-card:hover {{
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.08) !important;
    }}
    
    /* Benchmark Tile */
    .benchmark-tile {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 12px !important;
        padding: 16px !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.03) !important;
        color: {text_primary} !important;
    }}
    .benchmark-title {{
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: {text_secondary} !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        margin-bottom: 4px !important;
    }}
    .benchmark-price {{
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        color: {text_primary} !important;
        margin-bottom: 4px !important;
    }}
    
    /* Price Change Badges */
    .badge-pos {{
        display: inline-flex;
        align-items: center;
        background-color: {pos_bg};
        color: {pos_color};
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
    }}
    .badge-neg {{
        display: inline-flex;
        align-items: center;
        background-color: {neg_bg};
        color: {neg_color};
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
    }}
    .badge-neutral {{
        display: inline-flex;
        align-items: center;
        background-color: {chip_bg};
        color: {text_secondary};
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
    }}
    
    /* Tag Pill */
    .tag-pill {{
        background-color: {chip_bg} !important;
        color: {text_secondary} !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        padding: 2px 8px !important;
        border-radius: 12px !important;
        text-transform: uppercase !important;
        border: 1px solid {card_border} !important;
    }}
    .tag-cached {{
        background-color: {pos_bg} !important;
        color: {pos_color} !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        padding: 2px 8px !important;
        border-radius: 12px !important;
        border: 1px solid {accent_color} !important;
    }}
    
    /* Banners */
    .warning-banner {{
        background-color: {banner_bg} !important;
        border-left: 4px solid {banner_border} !important;
        border-radius: 8px !important;
        padding: 12px 18px !important;
        color: {text_primary} !important;
        font-size: 0.9rem !important;
        margin-bottom: 18px !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.03) !important;
    }}
    .warning-banner strong {{
        color: #b45309 !important;
    }}
    
    .verdict-banner {{
        background-color: #fef2f2 !important;
        border: 1px solid #fecaca !important;
        border-left: 4px solid #ef4444 !important;
        border-radius: 8px !important;
        padding: 12px 18px !important;
        color: #991b1b !important;
        font-size: 0.9rem !important;
        margin-bottom: 18px !important;
    }}
    
    .notice-banner {{
        background-color: #eff6ff !important;
        border-left: 4px solid #3b82f6 !important;
        border-radius: 8px !important;
        padding: 12px 18px !important;
        color: #1e40af !important;
        font-size: 0.9rem !important;
        margin-bottom: 18px !important;
    }}
    
    /* Metric Card */
    .metric-card {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 10px !important;
        padding: 14px 16px !important;
        color: {text_primary} !important;
    }}
    .metric-card-label {{
        font-size: 0.8rem !important;
        color: {text_secondary} !important;
        font-weight: 500 !important;
        margin-bottom: 2px !important;
    }}
    .metric-card-val {{
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        color: {text_primary} !important;
    }}
    
    /* Clean Sidebar */
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
        background-color: {card_bg} !important;
        border-right: 1px solid {card_border} !important;
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: {text_primary};
    }}
    
    /* Streamlit Native Inputs (Text, Number, Select) */
    div[data-baseweb="input"], div[data-baseweb="base-input"] {{
        background-color: {input_bg} !important;
        border: 1px solid {input_border} !important;
        border-radius: 8px !important;
        color: {text_primary} !important;
    }}
    input, textarea {{
        background-color: {input_bg} !important;
        color: {text_primary} !important;
    }}
    input::placeholder {{
        color: {text_secondary} !important;
    }}
    
    /* Streamlit Selectbox & Popovers */
    div[data-baseweb="select"] > div {{
        background-color: {input_bg} !important;
        border: 1px solid {input_border} !important;
        border-radius: 8px !important;
        color: {text_primary} !important;
    }}
    div[data-baseweb="popover"], ul[role="listbox"] {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        color: {text_primary} !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
    }}
    li[role="option"] {{
        color: {text_primary} !important;
        background-color: {card_bg} !important;
    }}
    li[role="option"]:hover, li[aria-selected="true"] {{
        background-color: {hover_bg} !important;
    }}
    
    /* Streamlit Expanders */
    [data-testid="stExpander"] {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 10px !important;
        color: {text_primary} !important;
        margin-bottom: 12px !important;
    }}
    [data-testid="stExpander"] summary {{
        color: {text_primary} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background-color: {hover_bg} !important;
    }}
    [data-testid="stExpander"] details {{
        background-color: {card_bg} !important;
    }}
    
    /* Streamlit Tables & DataFrames */
    table {{
        background-color: {card_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {card_border} !important;
        border-radius: 8px !important;
    }}
    th {{
        background-color: {chip_bg} !important;
        color: {text_secondary} !important;
        font-weight: 600 !important;
        border-bottom: 1px solid {card_border} !important;
    }}
    td {{
        color: {text_primary} !important;
        border-bottom: 1px solid {card_border} !important;
    }}
    [data-testid="stDataFrame"] {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 8px !important;
    }}
    
    /* Streamlit Metrics */
    [data-testid="stMetric"] {{
        background-color: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: {text_secondary} !important;
    }}
    [data-testid="stMetricValue"] {{
        color: {text_primary} !important;
    }}
    
    /* Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: transparent !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: {text_secondary} !important;
        background-color: transparent !important;
    }}
    .stTabs [data-baseweb="tab"][aria-selected="true"] {{
        color: {accent_color} !important;
        font-weight: 700 !important;
        border-bottom: 2px solid {accent_color} !important;
    }}
    
    /* Buttons */
    div.stButton > button {{
        background-color: {card_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {input_border} !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.45rem 1rem !important;
        transition: all 0.15s ease !important;
    }}
    div.stButton > button:hover {{
        border-color: {accent_color} !important;
        color: {accent_color} !important;
        background-color: {pos_bg} !important;
    }}
    
    /* Radio buttons in sidebar */
    [data-testid="stSidebar"] div[role="radiogroup"] label {{
        padding: 6px 10px;
        border-radius: 8px;
        transition: background-color 0.15s ease;
    }}
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background-color: {hover_bg};
    }}
    
    /* Hide default Streamlit decoration */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    </style>
    """
def get_workspace_css(theme="light"):
    dark = theme == "dark"
    background = "#101a24" if dark else "#fbfcfc"
    text = "#edf4f6" if dark else "#21323e"
    border = "#2e4050" if dark else "#e6ecec"
    card = "#182632" if dark else "#ffffff"
    return f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{background:{background}!important; color:{text}!important;}}
    .block-container {{max-width:1180px; padding-top:1.8rem; padding-bottom:3rem;}}
    h1 {{font-size:1.85rem!important; letter-spacing:-.045rem; padding-top:.8rem!important;}}
    h2 {{font-size:1.4rem!important;}}
    h3 {{font-size:1.2rem!important;}}
    [data-testid="stHeader"] {{display:none;}}
    .workspace-brand {{font-size:1.6rem; font-weight:750; color:{text}; letter-spacing:-.04rem;}}
    .workspace-brand span {{display:block; font-size:.78rem; font-weight:400; letter-spacing:0; color:#7b8a92; margin-top:.15rem;}}
    [data-testid="stVerticalBlockBorderWrapper"] {{border-color:{border}!important; border-radius:16px!important;}}
    [data-testid="stMetric"] {{background:{card}; border:0; border-radius:12px; padding:.4rem .2rem;}}
    [data-testid="stMetricValue"] {{font-size:1.7rem!important; letter-spacing:-.035rem;}}
    [data-testid="stPageLink"] a {{border-radius:9px; padding:.55rem .8rem!important;}}
    [data-testid="stPageLink"] a:hover {{background:rgba(8,127,112,.08)!important;}}
    [data-testid="stPageLink"] a[aria-current="page"] {{background:rgba(8,127,112,.10); color:#087f70;}}
    button {{transition:background-color .15s ease,border-color .15s ease; border-radius:10px!important;}}
    [data-testid="stForm"] {{padding:0!important;}}
    [data-testid="stTextInput"] input {{min-height:42px;}}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{color:#667780!important;}}
    [data-testid="stTabs"] button {{font-weight:600; padding:.65rem 1rem;}}
    [data-testid="stExpander"] {{border:1px solid {border}; border-radius:12px;}}
    hr {{margin:.8rem 0 1rem!important; border-color:{border}!important;}}
    @media(max-width:700px) {{
      .block-container {{padding-left:1rem; padding-right:1rem; padding-top:1.2rem;}}
      [data-testid="stMetricValue"] {{font-size:1.35rem!important;}}
      h1 {{font-size:1.6rem!important;}}
    }}
    @media(prefers-reduced-motion:reduce) {{button {{transition:none;}}}}
    </style>
    """
