// Only used by the self-contained download. Resolve Pyodide's distribution files
// from the embedded assets. No connection to the placeholder origin is made.
const offlineRoot="https://studio.invalid/vision/"
const filename=source=>String(source.url||source).split('/').pop()
const readBlob=self.fetch.bind(self)
self.fetch=async input=>{
  if(String(input.url||input).startsWith('blob:'))return readBlob(input)
  const name=filename(input)
  const body=self.resources[name]
  if(!body)throw Error('Missing embedded file '+name)
  const content=name.endsWith('.wasm')?'application/wasm':'application/octet-stream'
  return new Response(body,{headers:{'Content-Type':content}})
}
