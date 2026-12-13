TEXT=$(curl -s https://api.numes.ai/api/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-numes-v1-e9e2e671d472aa41f70ceb80b02dcdbb49a15a701150bcffb0a444b91a2b42b2" \
  -d '{
    "model": "amazon/ergo-1.0:free",
    "messages": [{"role": "user", "content": "Write one short English sentence welcoming viewers."}],
    "max_tokens": 600
  }' | python3 -c "import sys, json; data=json.load(sys.stdin); msg=data['choices'][0]['message']; out=(msg.get('content') or msg.get('reasoning') or '').strip(); print(out)")

edge-tts --text "$TEXT" --write-media ~/output.mp3
echo "Generated: $TEXT"
