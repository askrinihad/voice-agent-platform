"""
Run: python -m local_test.generate_token [room_name]

Generates a real, signed access token using your local dev credentials
(devkey/secret), for pasting into the local test page. Keeps the secret
server-side (this script), rather than embedding it in client-side
JavaScript, which is bad practice even for local testing.
"""

import sys
from livekit import api

ROOM_NAME = sys.argv[1] if len(sys.argv) > 1 else "local-test-room"

token = (
    api.AccessToken("devkey", "secret")
    .with_identity("local-test-user")
    .with_grants(api.VideoGrants(room_join=True, room=ROOM_NAME, can_publish=True, can_subscribe=True))
    .to_jwt()
)

print(f"Token for room '{ROOM_NAME}':\n")
print(token)
