export async function loadProfile(profileName) {
  const url = `./profiles/${profileName}/profile.ail`;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`profile fetch failed: ${res.status} ${res.statusText}`);
  }
  const text = await res.text();

  const endpointMatch = text.match(/delta_endpoint:\s*\"?([^\"]+?)\"?\s*$/m);
  const decodeMatch = text.match(/decode:\s*\"?([^\"]+?)\"?\s*$/m);
  const nameMatch = text.match(/name:\s*\"?([^\"]+?)\"?\s*$/m);

  return {
    name: nameMatch ? nameMatch[1] : profileName,
    delta_endpoint: endpointMatch ? endpointMatch[1] : null,
    decode: decodeMatch ? decodeMatch[1] : null,
    raw: text,
  };
}
