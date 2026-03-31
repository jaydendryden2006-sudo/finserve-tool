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


def convert_with_gemini_vision(page_images, bank_type, key, status_callback=None):
    """Send PDF page images directly to Gemini Vision for structured CSV extraction.
    This is far more accurate than OCR+text because Gemini can SEE the actual table layout."""

    genai.configure(api_key=key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    prompt = f"""You are a bank statement data extractor. I am showing you images of a {bank_type} bank statement.

CRITICAL RULES - YOU MUST FOLLOW ALL OF THESE:
1. PRESERVE THE EXACT COLUMN LAYOUT from the original bank statement. Do NOT merge, rename, or remove any columns.
2. Include ALL columns that appear in the statement - Date, Description, Debit, Credit, Fee, Balance, Reference, etc. - whatever columns the bank statement has.
3. Keep the Balance column if it exists - this is essential for verification.
4. Output ONLY valid CSV data with a header row and data rows. No markdown, no code blocks, no explanations, no commentary.
5. Use comma as delimiter. If a field contains commas, wrap it in double quotes.
6. Numbers must be plain numbers without currency symbols or spaces. Example: 15000.00 not R 15,000.00 and not R15000.00
7. Negative amounts should use a minus sign: -5500.00
8. Dates should be in DD/MM/YYYY format.
9. Every single transaction row from the statement MUST be included. Do not skip any rows.
10. Do NOT add any rows that are not in the original statement.
11. If the statement has separate Debit and Credit columns, keep them as separate columns - do NOT merge them into one Amount column.
12. If there are bank fees shown, include them as they appear in the statement.
13. Opening and closing balances should be included if shown in the statement.
14. Read the numbers VERY carefully from the image. Double-check each amount. Getting the numbers right is critical.

OUTPUT (CSV only, no other text):"""

    # Build the content parts: prompt text + all page images
    parts = [prompt]
    for img_data in page_images:
        parts.append({
            "mime_type": "image/png",
            "data": base64.b64encode(img_data).decode("utf-8")
        })

    response = model.generate_content(parts)
    return response.text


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

                # B. SEND TO GEMINI VISION
                # Process in batches of 5 pages to avoid token limits
                batch_dfs = []
                batch_size = 5

                for batch_start in range(0, num_pages, batch_size):
                    batch_end = min(batch_start + batch_size, num_pages)
                    batch_images = page_images[batch_start:batch_end]

                    if num_pages > batch_size:
                        status.write(
                            f"\U0001f9e0 Sending pages {batch_start+1}-{batch_end} of {num_pages} "
                            f"from {file_name} to Gemini Vision..."
                        )
                    else:
                        status.write(f"\U0001f9e0 Sending {file_name} to Gemini Vision for conversion...")

                    csv_result = convert_with_gemini_vision(batch_images, bank_mode, api_key)
                    batch_df = parse_csv_response(csv_result)

                    if batch_df is not None and not batch_df.empty:
                        batch_dfs.append(batch_df)

                # Combine batches
                if batch_dfs:
                    if len(batch_dfs) == 1:
                        df = batch_dfs[0]
                    else:
                        df = pd.concat(batch_dfs, ignore_index=True)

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
