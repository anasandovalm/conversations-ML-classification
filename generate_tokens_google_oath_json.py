from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [ # list of permissions being requested
    "https://www.googleapis.com/auth/drive", # full read/write, manage files
    "https://www.googleapis.com/auth/drive.file", # ability to manage files it creates
    "https://www.googleapis.com/auth/drive.readonly" # read-only access
]

flow = InstalledAppFlow.from_client_secrets_file(
    "client_secret_79215565592-f7eq6j3kv0mdl5vq41arb1l4mrdtdmu6.apps.googleusercontent.com.json",  # El JSON que te dio tu cliente
    SCOPES,
    redirect_uri='urn:ietf:wg:oauth:2.0:oob'
)

auth_url, _ = flow.authorization_url(prompt='consent', access_type='offline') # bouils a special Google login link

print("Envía este link a tu cliente:")
print(auth_url)

codigo = input("Pega el código que te dio: ")

flow.fetch_token(code=codigo) # token.json gets written to disk

with open("token.json", "w") as token:
    token.write(flow.credentials.to_json())

print("✅ Token generado: token.json")