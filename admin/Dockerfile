# Stage 1: build the console stylesheet (Tailwind CSS + daisyUI), font, icon sprite, PDF.js, Swagger UI and three.js
# from pinned packages
FROM node:26-alpine AS console-css
WORKDIR /build/css
COPY css/package.json css/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY css/ ./
COPY app/templates/ ../app/templates/
RUN npm run build \
 && node build-icons.mjs \
 && cp node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2 dist/inter.woff2 \
 && cp node_modules/pdfjs-dist/build/pdf.min.mjs node_modules/pdfjs-dist/build/pdf.worker.min.mjs dist/ \
 && cp node_modules/htmx.org/dist/htmx.min.js node_modules/marked/lib/marked.umd.js \
       node_modules/dompurify/dist/purify.min.js safe-markdown.js dist/ \
 && cp node_modules/three/build/three.module.js node_modules/three/build/three.core.js charts3d.js sutrava.svg sutrava-intro.webm sutrava-intro.jpg dist/ \
 && cp node_modules/three/LICENSE dist/three-LICENSE \
 && mkdir -p dist/swagger-ui \
 && cp node_modules/swagger-ui-dist/swagger-ui-bundle.js node_modules/swagger-ui-dist/swagger-ui.css \
       node_modules/swagger-ui-dist/favicon-32x32.png node_modules/swagger-ui-dist/LICENSE dist/swagger-ui/

# Stage 2: the application image
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
# OCR for images and scanned PDF pages (English + Hindi), and the PostgreSQL 17 client tools
# (pg_dump / pg_restore must match the server's major version) from the official PostgreSQL repository
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin \
      ca-certificates curl gnupg \
 && install -d /usr/share/postgresql-common/pgdg \
 && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
      | gpg --dearmor -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg \
 && . /etc/os-release \
 && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg] https://apt.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends postgresql-client-17 \
 && apt-get purge -y gnupg && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
COPY --from=console-css /build/css/dist/ app/static/dist/
RUN useradd --system --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
