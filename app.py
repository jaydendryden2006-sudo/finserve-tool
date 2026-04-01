import streamlit as st
import google.generativeai as genai
import pandas as pd
import fitz  # pymupdf
from PIL import Image
import io
import os
import csv
import time
import platform
import base64

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Finserve Zenith 3.0",
    page_icon="\U0001f3e6",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. LUXURY CSS (STYLING) ---
st.markdown("""
    <style>
        .stApp { background-color: #0E1117; color: #FFFFFF; }
        h1, h2, h3 { font-family: sans-serif; color: #D4AF37 !important; }
        .stButton>button {
            background: linear-gradient(135deg, #D4AF37 0%, #AA8A30 100%);
            color: black; border: none; font-weight: bold; width: 100%;
            padding: 15px; text-transform: uppercase; letter-spacing: 2px;
        }
        .stButton>button:hover { box-shadow: 0 0 15px rgba(212, 175, 55, 0.5); color:white;}
        .reportview-container .main .block-container { max-width: 950px; }
        div[data-testid="stMetricValue"] { color: #ffffff; }
        div[data-testid="stMetricLabel"] { color: #D4AF37; }
    </style>
""", unsafe_allow_html=True)

# --- 3. LOAD API KEY FROM config.txt ---
def load_api_key():
    """Load API key from config.txt file next to app.py."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.txt")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    return line
    return ""

# --- 4. SIDEBAR SETUP ---
with st.sidebar:
    st.header("\U0001f510 SECURITY ACCESS")
    saved_key = load_api_key()
    if saved_key:
        api_key = saved_key
        st.success("API Key loaded from config.txt")
    else:
        api_key = st.text_input("Gemini API Key", type="password",
                                help="Get a free key at https://aistudio.google.com/app/apikey")

    st.divider()
    st.header("\u2699\ufe0f CONFIGURATION")
    bank_mode = st.selectbox("Bank Type",
        ["Capitec", "Standard Bank", "FNB", "Nedbank", "ABSA", "Other"])

    st.divider()
    st.markdown("**System Info**")
    st.caption(f"Python: {platform.python_version()}")
    st.caption("Vision Engine: Gemini 2.0 Flash")
    st.caption("PDF Renderer: PyMuPDF")

# --- 5. CORE FUNCTIONS ---

def pdf_pages_to_images(uploaded_file, dpi=200):
    """Render each PDF page to a PNG image at the given DPI."""
    uploaded_file.seek(0)
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        images.append(img_data)
    doc.close()
    return images


def convert_with_gemini_vision(page_images, bank_type, key):
    """Send PDF page images directly to Gemini Vision for structured CSV extraction.
    Processes ONE page at a time for maximum accuracy."""

    genai.configure(api_key=key)
    model = genai.GenerativeModel(
        "gemini-2.0-flash",
        generation_config=genai.GenerationConfig(temperature=0)
    )

    prompt = f"""Look at this image of a {bank_type} bank statement page. Extract ONLY the transaction data that is VISIBLE in this image.

YOU MUST FOLLOW THESE RULES EXACTLY:
- ONLY extract data you can ACTUALLY SEE in the image. Do NOT guess, infer, or make up any data.
- If you cannot clearly read a number, write it exactly as you see it.
- Do NOT invent transactions. Do NOT add rows that are not visible.
- Do NOT change any numbers. Copy them EXACTLY as printed on the statement.
- Keep the EXACT same columns as the bank statement shows. If it has Date, Description, Debit, Credit, Balance - use those exact columns.
- Do NOT merge columns. If Debit and Credit are separate columns, keep them separate.
- Output ONLY CSV data. No markdown, no code blocks, no commentary, no explanations.
- Use comma as the delimiter.
- Remove currency symbols (R, ZAR) from numbers but keep the exact numeric value.
- Remove spaces from within numbers (e.g. "1 250.50" becomes "1250.50").
- Keep dates in the format shown on the statement.
- If a cell is empty in the original statement, leave it empty in the CSV.
- Include the header row ONLY if this appears to be the first page or if column headers are visible.
- If no transaction data is visible on this page (e.g. it is a cover page or summary), output ONLY the word: NODATA

OUTPUT:"""

    all_csv_parts = []
    header = None

    for img_data in page_images:
        parts = [
            prompt,
            {
                "mime_type": "image/png",
                "data": base64.b64encode(img_data).decode("utf-8")
            }
        ]

        response = model.generate_content(parts)
        page_csv = response.text.strip()

        if page_csv == "NODATA" or not page_csv:
            continue

        # Clean markdown wrappers
        if page_csv.startswith("```"):
            lines = page_csv.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            page_csv = "\n".join(lines).strip()

        if not page_csv:
            continue

        csv_lines = page_csv.strip().split("\n")

        if header is None:
            # First page with data - take header + all data
            header = csv_lines[0]
            all_csv_parts.append(page_csv)
        else:
            # Subsequent pages - skip the header row if it matches
            first_line = csv_lines[0].lower().strip()
            if any(kw in first_line for kw in ['date', 'description', 'balance', 'debit', 'credit', 'amount']):
                # This is a repeated header - skip it
                remaining = "\n".join(csv_lines[1:])
                if remaining.strip():
                    all_csv_parts.append(remaining)
            else:
                all_csv_parts.append(page_csv)

    return "\n".join(all_csv_parts)


def parse_csv_response(csv_text):
    """Parse the CSV text from Gemini into a pandas DataFrame."""
    csv_text = csv_text.strip()

    # Remove markdown code blocks if Gemini wrapped them
    if csv_text.startswith("```"):
        lines = csv_text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        csv_text = "\n".join(lines)

    csv_text = csv_text.strip()
    if not csv_text:
        return None

    try:
        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        if len(rows) < 2:
            return None

        header = rows[0]
        data = rows[1:]

        # Filter out completely empty rows
        data = [row for row in data if any(cell.strip() for cell in row)]

        # Ensure all rows have the same number of columns as header
        data = [row for row in data if len(row) == len(header)]

        if not data:
            return None

        df = pd.DataFrame(data, columns=header)

        # Convert numeric columns
        for col in df.columns:
            col_lower = col.strip().lower()
            if any(kw in col_lower for kw in ['amount', 'debit', 'credit', 'balance', 'fee', 'charge', 'payment', 'deposit']):
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(',', '').str.replace('R', '').str.replace(' ', '').str.strip(),
                    errors='coerce'
                )

        return df
    except Exception as e:
        return None


# --- 6. MAIN INTERFACE ---
st.title("FINSERVE 3.0 PRO")
st.caption("Bank Statement PDF to CSV/Excel Converter - Powered by Gemini Vision AI")

uploaded_files = st.file_uploader(
    "Drop Statement(s) Here", type="pdf", accept_multiple_files=True
)

if uploaded_files and st.button("CONVERT STATEMENTS"):
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    else:
        all_dfs = []
        status = st.empty()
        timer_display = st.empty()
        bar = st.progress(0)
        total_files = len(uploaded_files)
        start_time = time.time()

        def update_timer(step_done, total_steps):
            elapsed = time.time() - start_time
            if step_done > 0:
                est_total = elapsed / step_done * total_steps
                remaining = est_total - elapsed
                mins_e, secs_e = divmod(int(elapsed), 60)
                mins_r, secs_r = divmod(int(remaining), 60)
                timer_display.markdown(
                    f"**Elapsed:** {mins_e}m {secs_e:02d}s &nbsp;&nbsp; "
                    f"**Estimated remaining:** {mins_r}m {secs_r:02d}s"
                )
            else:
                timer_display.markdown("**Elapsed:** 0m 00s &nbsp;&nbsp; **Estimated remaining:** calculating...")

        for file_idx, uploaded_file in enumerate(uploaded_files):
            file_name = uploaded_file.name
            status.write(f"\U0001f4c2 Processing file {file_idx + 1}/{total_files}: {file_name}")

            try:
                # A. RENDER PDF PAGES TO IMAGES
                status.write(f"\U0001f4f7 Rendering PDF pages from {file_name}...")
                page_images = pdf_pages_to_images(uploaded_file)
                num_pages = len(page_images)
                status.write(f"\U0001f4f7 {num_pages} page(s) rendered from {file_name}")

                if num_pages == 0:
                    st.warning(f"No pages found in {file_name}. Skipping.")
                    bar.progress((file_idx + 1) / total_files)
                    continue

                # B. SEND EACH PAGE TO GEMINI VISION (one at a time for accuracy)
                status.write(f"\U0001f9e0 Sending {file_name} to Gemini Vision (page by page)...")

                csv_result = convert_with_gemini_vision(page_images, bank_mode, api_key)
                df = parse_csv_response(csv_result)

                if df is not None and not df.empty:
                    df.insert(0, "Source File", file_name)
                    all_dfs.append(df)
                    status.write(f"\u2705 {file_name}: {len(df)} transactions extracted")
                else:
                    st.warning(f"Could not parse data from {file_name}")

            except Exception as e:
                st.error(f"Error processing {file_name}: {e}")

            bar.progress((file_idx + 1) / total_files)
            update_timer(file_idx + 1, total_files)

        # C. DISPLAY & DOWNLOAD
        if all_dfs:
            if len(all_dfs) == 1:
                final_df = all_dfs[0]
            else:
                final_df = pd.concat(all_dfs, ignore_index=True)

            elapsed = time.time() - start_time
            mins, secs = divmod(int(elapsed), 60)
            status.write("\u2705 Conversion Complete.")
            timer_display.markdown(f"**Total time:** {mins}m {secs:02d}s")
            bar.empty()

            st.subheader("Converted Data")
            st.caption(f"{len(final_df)} total rows extracted")

            st.dataframe(final_df, use_container_width=True, height=400)

            # CSV Download
            csv_data = final_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="\U0001f4e5 DOWNLOAD CSV",
                data=csv_data,
                file_name=f"bank_statement_{bank_mode}.csv",
                mime="text/csv",
            )

            # Excel Download
            excel_buffer = io.BytesIO()
            final_df.to_excel(excel_buffer, index=False, engine="openpyxl")
            excel_buffer.seek(0)
            st.download_button(
                label="\U0001f4e5 DOWNLOAD EXCEL",
                data=excel_buffer,
                file_name=f"bank_statement_{bank_mode}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        else:
            st.error("No data could be extracted. Please check the PDF quality.")
