TOPIC="${1:-a determined young anime hero standing on a cliff overlooking misty mountains at golden sunset}"

PROMPT=$(curl -s https://api.numes.ai/api/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-numes-v1-e9e2e671d472aa41f70ceb80b02dcdbb49a15a701150bcffb0a444b91a2b42b2" \
  -d "{
    \"model\": \"amazon/ergo-1.0:free\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Write one detailed English anime image prompt (max 35 words, include lighting, camera angle, and anime style) for: ${TOPIC}. Output only the prompt.\"}],
    \"max_tokens\": 600
  }" | python3 -c "import sys, json; data=json.load(sys.stdin); msg=data['choices'][0]['message']; out=(msg.get('content') or msg.get('reasoning') or '').strip().splitlines()[-1].strip('\"'); print(out)")

[ -z "$PROMPT" ] && PROMPT="$TOPIC, high quality anime style, dramatic lighting"

ENCODED=$(python3 -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))" "$PROMPT")
curl -s -L "https://image.pollinations.ai/prompt/${ENCODED}?width=1280&height=720&nologo=true" -o ~/scene1.png
cp ~/scene1.png /sdcard/Download/scene1.png 2>/dev/null || true
echo "Prompt: $PROMPT"
ls -lh ~/scene1.png
