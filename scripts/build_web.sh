#!/bin/sh
set -eu

# 1. Check required environment variables
if [ -z "${VSEARCH_API_BASE:-}" ]; then
  echo "Error: VSEARCH_API_BASE environment variable is required and cannot be empty" >&2
  exit 1
fi

if [ -z "${VSEARCH_PUBLIC_KEY:-}" ]; then
  echo "Error: VSEARCH_PUBLIC_KEY environment variable is required and cannot be empty" >&2
  exit 1
fi

# 2. Reject values containing forbidden characters: |, &, \, newline, or space
NL='
'
case "$VSEARCH_API_BASE" in
  *"|"* | *"&"* | *"\\"* | *" "* | *"$NL"*)
    echo "Error: VSEARCH_API_BASE contains invalid characters (pipe, ampersand, backslash, space, or newline are forbidden)" >&2
    exit 1
    ;;
esac

case "$VSEARCH_PUBLIC_KEY" in
  *"|"* | *"&"* | *"\\"* | *" "* | *"$NL"*)
    echo "Error: VSEARCH_PUBLIC_KEY contains invalid characters (pipe, ampersand, backslash, space, or newline are forbidden)" >&2
    exit 1
    ;;
esac

# 3. Ensure template exists and create output directory
TEMPLATE="src/vsearch/api/templates/index.html"
if [ ! -f "$TEMPLATE" ]; then
  echo "Error: Template file $TEMPLATE not found" >&2
  exit 1
fi

mkdir -p web

# 4. Perform replacements
sed \
  -e "s|__API_BASE__|$VSEARCH_API_BASE|g" \
  -e "s|__PUBLIC_KEY__|$VSEARCH_PUBLIC_KEY|g" \
  -e "s|{{ PUBLIC_KEY }}|$VSEARCH_PUBLIC_KEY|g" \
  -e 's|{{ HAS_ASSISTANT }}|true|g' \
  "$TEMPLATE" > web/index.html

# 5. Verify no unresolved placeholders remain
if grep -q "__API_BASE__" web/index.html; then
  echo "Error: Placeholder __API_BASE__ remained unresolved in web/index.html" >&2
  exit 1
fi

if grep -q "__PUBLIC_KEY__" web/index.html; then
  echo "Error: Placeholder __PUBLIC_KEY__ remained unresolved in web/index.html" >&2
  exit 1
fi

if grep -q "{{" web/index.html; then
  echo "Error: Unresolved template tag '{{' remained in web/index.html" >&2
  exit 1
fi

echo "Successfully built web/index.html"
