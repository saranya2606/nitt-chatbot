import React, {useState, useRef} from 'react'


export default function ChatWindow(){
const [messages, setMessages] = useState([
{role: 'bot', text: 'Hi! I can help with college info. Ask me anything.'}
])
const [input, setInput] = useState('')
const [loading, setLoading] = useState(false)
const ref = useRef()


const send = async () =>{
if(!input.trim()) return
const userMsg = {role:'user', text: input}
setMessages(m=>[...m, userMsg])
setInput('')
setLoading(true)
try{
const resp = await fetch('http://localhost:8000/ask', {
method: 'POST',
headers: {'Content-Type':'application/json'},
body: JSON.stringify({question: input})
})
const data = await resp.json()
const botMsg = {role:'bot', text: data.answer || data}
setMessages(m=>[...m, botMsg])
}catch(err){
setMessages(m=>[...m, {role:'bot', text: 'Error: could not contact server.'}])
}finally{setLoading(false)}
}


return (
<div className="chat-window">
<div className="messages">
{messages.map((m,i)=> (
<div key={i} className={m.role === 'user' ? 'msg user' : 'msg bot'}>{m.text}</div>
))}
</div>
<div className="composer">
<input value={input} onChange={e=>setInput(e.target.value)} placeholder="Ask about hostels, fees, maps..."/>
<button onClick={send} disabled={loading}>{loading? '...' : 'Send'}</button>
</div>
</div>
)
}