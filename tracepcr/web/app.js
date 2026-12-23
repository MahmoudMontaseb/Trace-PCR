"use strict";
const $ = id => document.getElementById(id);
const paths = {
  plus:"M12 5v14M5 12h14", library:"M4 4h4v16H4z M11 4h3v16h-3z M16 5l3-1 4 15-3 1z",
  monitor:"M3 4h18v13H3z M8 21h8 M12 17v4", sidebar:"M3 4h18v16H3z M9 4v16",
  clip:"M8 14l7-7a3 3 0 014 4l-9 9a5 5 0 01-7-7L13 3 M8 14a1.5 1.5 0 002 2l7-7",
  send:"M12 19V5 M6 11l6-6 6 6", file:"M6 3h8l4 4v14H6z M14 3v5h4",
  layers:"M3 8l9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5",
  chat:"M3 4h18v13H9l-5 4v-4H3z", trash:"M4 6h16 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7"
};
function icon(name) {
  const node=document.createElement("i");
  node.setAttribute("aria-hidden","true");
  node.innerHTML='<svg viewBox="0 0 24 24"><path d="'+paths[name]+'"/></svg>';
  return node;
}
document.querySelectorAll("[data-icon]").forEach(n=>n.replaceWith(icon(n.dataset.icon)));
const accession=["GSE41998","GSE20194","GSE20271","GSE32646"];
const metadata=["GPL571","GPL96","GPL96","GPL570"];
const steps={answer_question:"Answering your question from the inspection",prepare_plan:"Preparing your study summary",intake:"Checking source files",fetch_series:"Downloading the GEO matrix from NCBI",clean_arrays:"Checking array quality and normalizing expression",qwen_mapping:"Waiting for Qwen to propose field links",package_files:"Creating your download",local_qwen:"Using local Qwen",live_gemini:"Gemini",live_groq:"Using Groq",open_study:"Verifying the selected file and study dictionary",inspect_input:"Inspecting input",study_metadata:"Retrieving the study dictionary",lookup_evidence:"Looking up evidence",submit_mapping:"Submitting field mappings",request_field_description:"Requesting field clarification",validate_exports:"Validating and exporting tables"};
let sources=[], chat=null, selected=null, timer=null, generation=0, pending=false;
function el(tag,txt,cls){const n=document.createElement(tag);if(txt!==undefined)n.textContent=txt;if(cls)n.className=cls;return n;}
function sourceKey(value){
  return typeof value==="string"?value:`${value.name}:${value.size}:${value.lastModified}`;
}
function showSelection(){
  $("all").textContent=accession.every(id=>sources.includes(id))?"Clear selection":"Select all four";
  $("send-label").textContent=selected?"Send":sources.length===1?"Inspect study":"Inspect studies";
  $("send").title=$("send-label").textContent;
  $("send").setAttribute("aria-label",$("send-label").textContent);
  $("source-hint").textContent=sources.length?sources.length+" selected":"";
  $("attachment").hidden=!sources.some(item=>typeof item!=="string");
  const count=`${sources.length} selected`;
  $("attachment-count").textContent=count;
  $("library-count").textContent=count;
  $("attachment-list").replaceChildren(...sources.map(value=>{
    const name=value.name||value, chip=el("div",undefined,"attachment-chip");
    const remove=el("button","×");remove.type="button";remove.disabled=pending;
    remove.setAttribute("aria-label",`Remove ${name}`);
    remove.onclick=()=>{sources=sources.filter(item=>item!==value);showSelection()};
    chip.append(icon("file"),el("span",name),remove);
    return chip;
  }));
  document.querySelectorAll(".study").forEach(node=>{
    const active=sources.includes(node.dataset.id);
    node.classList.toggle("selected",active);
    node.setAttribute("aria-pressed",String(active));
    node.querySelector(".choose").textContent=active?"✓":"+";
  });
}
function addSources(values){
  const combined=new Map(sources.map(item=>[sourceKey(item),item]));
  for(const value of values)combined.set(sourceKey(value),value);
  if(combined.size>accession.length){$("feedback").textContent="Select at most four datasets.";return}
  sources=[...combined.values()];showSelection();$("feedback").textContent="";
}
accession.forEach((id,i)=>{
  const btn=el("button",undefined,"study");btn.type="button";btn.dataset.id=id;
  const label=el("div");label.append(el("strong",id),el("span",metadata[i],"meta"));
  btn.append(icon("layers"),label,el("span","+","choose"));
  btn.onclick=()=>{
    if(selected||pending)resetChat();
    if(sources.includes(id)){sources=sources.filter(item=>item!==id);showSelection()}
    else addSources([id]);
  };
  $("studies").append(btn);
  const tile=btn.cloneNode(true);
  tile.querySelector("i").replaceWith(fingerprint(i));
  tile.querySelector(".meta").textContent=metadata[i]+" · "+[279,278,178,115][i]+" arrays";
  tile.onclick=()=>{if(!pending)btn.click()};
  $("shelf").append(tile);
});
async function api(url,options={}){
  const r=await fetch(url,{...options,headers:{"X-Trace-Client":"dashboard",...options.headers}});
  if(!r.ok)throw Error((await r.text()).slice(0,420)||r.statusText);
  return r.json();
}
function closeRail(){document.body.classList.remove("rail-open")}
function toggleControls(){
  const busy=!!chat&&["running","queued"].includes(chat.status);
  $("send").disabled=pending||busy||!!chat&&!chat.decision&&chat.status!=="plan";
  $("prompt").disabled=$("send").disabled;
  $("mode").disabled=!!selected||pending;
  $("mode").onchange=()=>{$("privacy").textContent=selected?"":({
    auto:"Groq receives your prompt and study summaries. Local Qwen is the backup.",
    gemini:"Send prompts and summaries to Gemini.", cloud:"Groq with Gemini fallback.",
    live:"Your prompt and study summaries are sent to Groq.",
    local:"Python inspects your files. Qwen proposes field mappings when you run the next step.",
    demo:"No AI calls. Scripted replies guide the same Python processing on your data."
  })[$("mode").value]};
  $("mode").onchange();
  $("source-hint").hidden=!!selected;showSelection();
  document.querySelectorAll(".prepare-button").forEach(btn=>btn.disabled=pending||busy);
  $("prompt").placeholder=selected?"Ask for rows, counts, or an explanation…":"Paste a GEO link, enter a GSE ID or ask a question…";
}
function resetChat(){
  $("scroll").onscroll=null;$("chat-actions").hidden=true;$("chat-title").textContent="";generation++;clearTimeout(timer);chat=null;selected=null;pending=false;sources=[];showSelection();closeRail();
  $("file").value="";$("prompt").value="";$("thread").hidden=true;
  $("welcome").hidden=false;toggleControls();$("scroll").scrollTop=0;
  list().catch(showError);
}
function fresh(){resetChat();$("feedback").textContent=""}
function showError(e){$("feedback").textContent=e.message||String(e)}
async function list(){
  const items=await api("/api/chats");
  $("history").replaceChildren();
  if(!items.length)$("history").append(el("div","No recent intakes","empty"));
  const projects=[...new Set(items.map(x=>x.project).filter(Boolean))].sort();
  $("projects").replaceChildren(...projects.map(name=>el("option",name)));
  const sections=[["Pinned",items.filter(x=>x.pinned)],["Recent intakes",items.filter(x=>!x.pinned&&!x.project)],
    ...projects.map(name=>["Project · "+name,items.filter(x=>x.project===name)])];
  for(const [name,chats] of sections){
    if(!chats.length)continue;
    $("history").append(el("div",name,"rail-label"));
    for(const item of chats){
      const row=el("div",undefined,"history-row"+(selected===item.id?" active":""));
      const button=el("button",undefined,"history-item");
      const title=item.title===accession.join(", ")?"All four studies":item.title;
      const caption=el("span",title);
      const status=item.output?item.output+" · "+item.rows+" rows":({queued:"Waiting",running:"Processing",plan:"Inspected",error:"Error",interrupted:"Interrupted"})[item.status];
      const date=new Date(item.created);
      if(!isNaN(date))caption.append(el("small",(status||date.toLocaleDateString("en-GB",{day:"numeric",month:"short"}))+" · "+date.toLocaleTimeString("en-GB",{hour:"2-digit",minute:"2-digit"})));
      button.title=item.title+" · "+date.toLocaleString();
      button.append(icon("layers"),caption);button.onclick=()=>openChat(item.id);
      const more=el("button","•••","remove-chat");
      more.setAttribute("aria-label","Options for "+item.title);
      more.onclick=()=>chatOptions(item,more);
      row.append(button,more);$("history").append(row);
    }
  }
}
async function updateChat(item,changes){
  await api("/api/chats/"+item.id,{method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify(changes)});
  if(selected===item.id)await openChat(item.id);else await list();
}
function chatOptions(item,anchor){
  const menu=$("options"),items=$("option-list");
  items.replaceChildren();
  function action(label,fn){
    const button=el("button",label);button.onclick=()=>{menu.close();Promise.resolve(fn()).catch(showError)};
    items.append(button);return button;
  }
  action(item.pinned?"Unpin":"Pin",()=>updateChat(item,{pinned:!item.pinned}));
  function edit(key,label){
    $("edit-label").textContent=label;
    const input=$("edit-name");input.value=item[key]||"";input.required=key==="title";
    if(key==="project")input.setAttribute("list","projects");else input.removeAttribute("list");
    $("edit-form").onsubmit=e=>{e.preventDefault();$("edit-chat").close();updateChat(item,{[key]:input.value}).catch(showError)};
    $("edit-chat").showModal();input.select();
  }
  action("Rename",()=>edit("title","Intake name"));
  action(item.project?"Change project":"Add to project",()=>edit("project","Project name"));
  if(item.project)action("Remove from project",()=>updateChat(item,{project:""}));
  action("Remove intake",()=>{
    const dialog=$("delete-chat");dialog.dataset.chat=item.id;dialog.returnValue="";
    $("delete-description").textContent="Remove “"+item.title+"” from this workspace? Your local study files are kept.";dialog.showModal();
  }).disabled=["running","queued"].includes(item.status);
  menu.showModal();
  const rect=anchor.getBoundingClientRect();
  menu.style.left=Math.max(8,Math.min(rect.left,innerWidth-menu.offsetWidth-8))+"px";
  menu.style.top=Math.max(8,Math.min(rect.bottom,innerHeight-menu.offsetHeight-8))+"px";
}
$("cancel-edit").onclick=()=>$("edit-chat").close();
async function previewOriginal(place, id, index){
  try{
    const data=await api(`/api/chats/${id}/source-preview/${index}`);
    place.replaceChildren(showTable(data));
  }catch(error){place.textContent=error.message}
}
$("files").onclick=()=>{
  const links=$("file-links");links.replaceChildren();
  function link(name,url){const a=el("a",name);a.href=url;a.download="";links.append(a)}
  links.append(el("h3","Original inputs"));
  (chat.sources||[{name:chat.source_name}]).forEach((item,index)=>{
    link(item.name,`/api/chats/${chat.id}/source/${index}`);
    const preview=el("button","Preview original","view-switch"), place=el("div");
    const id=chat.id;
    preview.onclick=()=>previewOriginal(place,id,index);
    links.append(preview,place);
  });
  if(chat.delivery)link("Download prepared package","/api/chats/"+chat.id+"/package");
  if(chat.files?.length){links.append(el("h3","Exports"));for(const name of chat.files)link(name,"/api/chats/"+chat.id+"/files/"+name)}
  $("file-list").showModal();
};
$("share").onclick=()=>{
  const observed=chat.decision?.observed;
  const lines=[chat.title,chat.study,chat.delivery?.status||chat.status,observed && observed.sample_count+" samples · "+observed.feature_count+" probes",
    chat.outcome_explanations?.en,...(chat.decision?.open_questions||[])].filter(Boolean);
  const url=URL.createObjectURL(new Blob([lines.join("\n\n")],{type:"text/plain;charset=utf-8"}));
  const a=el("a");a.href=url;a.download="TRACE-intake-summary.txt";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$("delete-chat").onclose=async function(){
  if(this.returnValue!=="delete")return;
  try{
    await api("/api/chats/"+this.dataset.chat,{method:"DELETE"});
    if(selected===this.dataset.chat)fresh();else await list();
  }catch(error){showError(error)}
};
function details(title,items){
  const d=el("details",undefined,"report");d.append(el("summary",title));
  const ul=el("ul");items.forEach(x=>ul.append(el("li",x)));d.append(ul);return d;
}
const clinicalLabels={sample_id:"Sample",pcr_binary:"pCR outcome",er_status:"ER",pr_status:"PR",her2_status:"HER2"};
function showTable(data, query){
  const box=el("section",undefined,"data-preview");
  const clinical=data.source==="samples.tsv" && !query?.columns?.length && data.columns.includes("pcr_binary") && data.columns.includes("sample_id");
  const title=el("div",undefined,"preview-title");
  title.append(el("h2",clinical?"Sample overview":data.source),el("span",`${data.rows.length} shown · ${data.total} matching`,"meta"));
  box.append(title);
  if(!data.rows.length)return box;
  const search=el("input");
  search.type="search";
  search.placeholder="Filter visible rows";
  search.setAttribute("aria-label",`Filter visible rows from ${data.source}`);
  const table=el("table"),head=el("thead"),headers=el("tr"),body=el("tbody");
  head.append(headers);
  const full=el("button","Original fields","view-switch");
  full.type="button";full.setAttribute("aria-pressed","false");
  function draw(){
    const overview=clinical && full.getAttribute("aria-pressed")==="false";
    const fields=overview?Object.keys(clinicalLabels).filter(key=>data.columns.includes(key)):data.columns;
    headers.replaceChildren();body.replaceChildren();
    const indices=fields.map(key=>data.columns.indexOf(key));
    fields.forEach(key=>{
      const th=el("th",overview?clinicalLabels[key]:key);th.scope="col";headers.append(th);
    });
    for(const row of data.rows){
      const tr=el("tr");
      indices.forEach((index,i)=>{
        const raw=row[index], key=fields[i];
        let value=raw===""?"—":String(raw);
        if(overview && key==="pcr_binary"){
          value=({"1":"Yes","0":"No","":"Needs review"})[raw]??value;
        }
        const cell=el("td",value);
        if(overview && key==="pcr_binary" && raw==="")cell.className="review-cell";
        tr.append(cell);
      });
      body.append(tr);
    }
    if(clinical)full.textContent=overview?"Show original fields":"Show overview";
    search.oninput();
  }
  search.oninput=()=>{
    const needle=search.value.trim().toLowerCase();
    for(const row of body.rows)row.hidden=!!needle&&![...row.cells].some(cell=>cell.textContent.toLowerCase().includes(needle));
  };
  full.onclick=()=>{full.setAttribute("aria-pressed",String(full.getAttribute("aria-pressed")==="false"));draw()};
  draw();
  table.append(head,body);
  const scroll=el("div",undefined,"table-scroll");
  scroll.tabIndex=0;
  scroll.setAttribute("aria-label",`${data.source} preview`);
  scroll.append(table);
  const filters=el("div",undefined,"table-tools");filters.append(search);if(clinical)filters.append(full);
  box.append(filters,scroll);
  if(clinical)box.append(el("p","pCR is the outcome. Yes = 1 · No = 0 · Needs review = unassigned.","table-note"));
  return box;
}
function showMessage(target, message){
  const node=el("div",message.content,"message"+(message.role==="user"?" user-msg":""));
  node.dir="auto";
  target.append(node);
  if(message.response_mode)target.append(el("p",providerLabel(message.response_mode)+(message.fallback?.length?" · "+message.fallback.join(", "):""),"meta"));
  if(message.planning_tools?.length){
    const log=details("Planning tool calls",message.planning_tools.map(call=>[call.study,call.tool,call.status].filter(Boolean).join(" · ")));
    log.append(el("pre",JSON.stringify(message.planning_tools,null,2)));
    target.append(log);
  }
}
function comparisonView(chat, priorStudy){
  const section=el("section",undefined,"data-preview comparison");
  const header=el("div",undefined,"preview-title");
  header.append(el("h2","Before & After"));
  const files=el("button","Browse files","view-switch");
  files.type="button";files.onclick=()=>$("files").click();header.append(files);
  section.append(header);
  const picker=el("select");
  picker.setAttribute("aria-label","Dataset to compare");
  picker.append(...chat.comparison.map(entry=>{
    const option=el("option",entry.study);option.value=entry.study;return option;
  }));
  if(chat.comparison.some(entry=>entry.study===priorStudy))picker.value=priorStudy;
  else if(chat.comparison.some(row=>row.study==="Combined"))picker.value="Combined";
  picker.hidden=chat.comparison.length===1;
  const body=el("div",undefined,"comparison-body");
  section.append(picker,body);
  const format=value=>typeof value==="number"?value.toLocaleString():value??"—";
  const counts=items=>items&&Object.keys(items).length
    ?Object.entries(items).map(([label,count])=>`${label==="field_absent"?"Field absent":label||"Blank"} (${format(count)})`).join(" · "):"—";
  function draw(){
    const entry=chat.comparison.find(row=>row.study===picker.value);
    const before=entry.before, after=entry.after||{};
    body.replaceChildren();

    const table=el("table");
    const rawLabels=before.labels_by_cohort
      ?Object.entries(before.labels_by_cohort).map(([study,labels])=>`${study}: ${counts(labels)}`).join("\n")
      :counts(before.labels);
    const rows=[
      ["Measure","Before","After"],["Samples",before.samples,after.samples],
      [entry.study==="Combined"?"Distinct probes (before = union)":"Probes",before.probes,after.probes],
      ["Missing expression cells",before.expression_missing_cells,after.expression_missing_cells],
      ["Unresolved pCR labels",before.unresolved_labels,after.unresolved_labels],
      ["Unresolved after mapping, before exclusions",null,entry.unresolved_at_intake],
      ["pCR labels",rawLabels,counts(after.labels)],
      ["Excluded samples",null,after.excluded],["Exclusion reasons",null,counts(after.exclusions)],
      ["Repeated GSM occurrences",before.duplicate_gsm,null],
      ["Repeated patient arrays excluded",null,after.repeated_patient_arrays],
      ["GSM order verified",null,after.gsm_alignment==null?null:after.gsm_alignment?"Yes":"No"]
    ];
    for(const [index,values] of rows.entries()){
      if(index&&values[1]==null&&values[2]==null)continue;
      const row=el("tr");for(const value of values)row.append(el(index===0?"th":"td",format(value)));
      table.append(row);
    }
    const scroll=el("div",undefined,"table-scroll");scroll.append(table);body.append(scroll);
    if(entry.after){
      const charts=el("div",undefined,"comparison-charts");
      for(const [label,key] of [["Samples","samples"],["Probes","probes"]]){
        if(before[key]===after[key])continue;
        const group=el("div");
        group.append(el("strong",label));
        const maximum=Math.max(before[key],after[key],1);
        for(const [stage,value] of [["Before",before[key]],["After",after[key]]]){
          const line=el("div",undefined,"comparison-bar");
          const bar=el("meter");bar.min=0;bar.max=maximum;bar.value=value;
          bar.setAttribute("aria-label",`${label} ${stage.toLowerCase()}: ${value}`);
          line.append(el("span",stage),bar,el("span",format(value)));
          group.append(line);
        }
        charts.append(group);
      }
      body.append(charts);
      if(chat.files?.includes("samples.csv")){
        const preview=el("button","Preview processed samples","view-switch");preview.type="button";
        preview.onclick=()=>{if(!pending)askChat(`Preview retained samples for ${entry.study}.`,"samples",
          entry.study==="Combined"?null:entry.study)};
        body.append(preview);
      }
    }
    if(entry.study==="Combined")body.append(el("p","The source pCR counts remain grouped by study because the raw codes differ.","table-note"));
    if(after.exclusions?.["pCR outcome missing"]){
      body.append(el("p","Arrays without a documented pCR outcome were excluded from the retained cohort.","table-note"));
    }
  }
  picker.onchange=draw;draw();
  return section;
}
function renderMessages(target,messages){
  for(const m of messages){
    showMessage(target,m);
    const tableQueries=(m.queries||[]).filter(q=>q.operation!=="count"||q.group_by);
    (m.tables||[]).forEach((table,index)=>target.append(showTable(table,tableQueries[index])));
    if(m.queries?.length){
      const queries=details("Data sources",m.queries.map(q=>
        `${q.table} · ${q.operation}`+
        (q.filter_column?` · ${q.filter_column} ${q.operator} ${q.filter_value??""}`:"")
      ));
      target.append(queries);
    }
  }
}
function render(c){
  chat=c;selected=c.id;$("chat-title").textContent=c.title;$("chat-actions").hidden=false;$("share").disabled=!c.decision;
  const target=$("thread"), wasOpen=target.querySelector(".steps")?.open && target.dataset.id===c.id;
  const priorStudy=target.dataset.id===c.id?target.querySelector(".comparison select")?.value:null;
  target.dataset.id=c.id;target.replaceChildren();target.hidden=false;$("welcome").hidden=true;
  $("mode").value=c.mode;sources=[];showSelection();$("feedback").textContent="";
  target.append(el("h1",c.study||c.title));
  const user=el("div",c.request||"Inspect this study and prepare the intake report.","message user-msg");user.dir="auto";if(c.request)target.append(user);
  renderWorkflow(target,c);
  const split=c.prior_messages??(c.decision?0:c.messages.length);
  renderMessages(target,c.messages.slice(0,split));
  const busy=["queued","running"].includes(c.status);
  if(busy)showProgress(target,c);
  if(busy&&c.inspection){
    const stop=el("button",c.cancelling?"Stopping after the current operation…":"Stop preparation","view-switch");
    stop.disabled=c.cancelling;
    stop.onclick=async()=>{
      stop.disabled=true;
      try{await api("/api/chats/"+c.id+"/cancel",{method:"POST"})}catch(error){showError(error)}
    };
    target.append(stop);
  }
  if(c.error)target.append(el("p",c.error,"report"));
  if(c.planning_reply&&!busy&&!c.delivery){
    const note=el("details");note.append(el("summary","Inspection notes · "+providerLabel(c.planning_reply.response_mode)));
    note.open=!!c.request&&c.status==="plan";
    if(c.planning_reply.fallback_reason==="rate_limit")target.append(el("p","Rate limit (429). Inspection is available, but the model could not answer.","attention"));
    showMessage(note,c.planning_reply);target.append(note);
  }
  if(c.status==="plan"||c.can_retry)preparationOptions(target,c);
  if(c.delivery){
    const log=details("Processing steps",c.events.map(eventLabel));
    log.classList.add("steps");
    log.open=!!wasOpen;
    if(c.tools)log.append(el("pre",JSON.stringify(c.tools,null,2)));
    target.append(log);
    showDelivery(target,c);
  }
  if(c.decision&&!c.delivery){
    const d=c.decision,s=d.observed;
    const ar=/[\u0621-\u064a]/.test(c.request);
    const status={
      BLOCK:ar?"تعذّر تجهيز الدراسة. راجع سبب المشكلة تحت.":"Intake blocked. Review the input correction below.",
      REVIEW:ar?"النتيجة محتاجة مراجعة.":"The report needs review.",
      READY_FOR_AUDIT:ar?"النتيجة جاهزة للتدقيق.":"The report is ready for audit."
    };
    const message=[
      s.sample_count==null?"":ar
        ? `اتراجعت بيانات ${s.sample_count.toLocaleString()} عينة و${s.feature_count.toLocaleString()} مجس.`
        : `Inspected ${s.sample_count.toLocaleString()} samples and ${s.feature_count.toLocaleString()} probes.`,
      c.delivery?.questions.length?(ar?"تم تجهيز الملفات مع أسئلة مفتوحة.":"Files prepared with open questions. See the handoff before using these data."):status[c.status],
      c.outcome_explanations?.[ar?"ar":"en"]
        || (d.unresolved_outcome_samples===null&&c.status!=="BLOCK"
          ? (ar?"تفسير نتيجة الدراسة محتاج دليل إضافي.":"Outcome mapping requires evidence."):"")
    ].filter(Boolean).join("\n\n");
    const summary=el("p",message,"message");summary.dir="auto";target.append(summary);
    if(c.status==="BLOCK"&&d.open_questions.length)target.append(details("Input correction",d.open_questions));
    const rules=Object.entries(d.applied).map(([name,r])=>r.source_field+" → "+name+" · "+r.evidence_ids.join(", "));
    if(rules.length)target.append(details("Verified mappings · "+rules.length,rules));
  }
  if(c.decision&&c.comparison?.some(row=>row.after)){
    if(!c.combined&&c.delivery){
      const info=el("details");
      info.append(el("summary","File dimensions and integrity checks"),comparisonView(c,priorStudy));
      target.append(info);
    }else target.append(comparisonView(c,priorStudy));
  }
  const log=details("Activity & evidence · "+c.events.length,c.events.map(k=>steps[k]||k));log.classList.add("steps");log.open=!!wasOpen;
  if(!c.delivery&&c.decision?.open_questions.length&&c.status!=="BLOCK")log.append(details("Open questions",c.decision.open_questions));
  if(c.tools)log.append(el("pre",JSON.stringify(c.tools,null,2)));
  if(!c.delivery&&!busy&&(c.events.length||c.tools))target.append(log);
  if(c.files){
    const files=el("div",undefined,"downloads");
    const artifacts=el("details");artifacts.append(el("summary","Individual files and technical records"));
    const links=el("div",undefined,"downloads");
    for(const name of c.files){
      const a=el("a",name);a.href="/api/chats/"+c.id+"/files/"+name;a.download=name;links.append(a);
    }
    const previews={"samples.tsv":"samples","samples.csv":"samples","expression.tsv.gz":"expression","expression.parquet":"expression",
      "samples_all_with_exclusions.csv":"exclusions","label_mapping_report.csv":"mappings"};
    for(const [name,table] of Object.entries(previews)){
      if(!c.files.includes(name))continue;
      const preview=el("button",`Preview ${table}`);
      preview.type="button";
      preview.onclick=()=>{if(!pending)askChat(`Show the first 10 rows of ${table}.`,table)};
      files.append(preview);
    }
    artifacts.append(links);target.append(files,artifacts);
  }
  renderMessages(target,c.messages.slice(split));
  toggleControls();
}
async function openChat(id){
  const g=++generation;clearTimeout(timer);selected=id;pending=false;closeRail();
  const scroll=$("scroll");
  let lastState="",following=true;
  const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
  const track=()=>{
    following=scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<90;
  };
  scroll.onscroll=null;
  if($("thread").dataset.id!==id)scroll.scrollTop=0;
  const poll=async()=>{
    try{
      const c=await api("/api/chats/"+id);
      if(g!==generation)return;
      const busy=["queued","running"].includes(c.status);
      const state=[c.status,c.events.length,c.cancelling].join("/");
      if(state!==lastState){
        const first=!lastState;
        lastState=state;
        render(c);
        if(busy){
          if(first||following)scroll.scrollTop=scroll.scrollHeight;
          scroll.onscroll=track;
        }else{
          if(!first)list().catch(showError);
          scroll.onscroll=null;
          const result=$("after-result");
          if(result)result.scrollIntoView({block:"start",behavior:first||reduced?"instant":"smooth"});
          else if(c.status==="plan"){
            $("thread").querySelector(".choices")?.scrollIntoView({block:"nearest",behavior:reduced?"instant":"smooth"});
          }else scroll.scrollTop=0;
        }
      }
      if(busy){
        if($("elapsed"))$("elapsed").textContent=Math.max(0,Math.floor((Date.now()-Date.parse(c.started_at))/1000))+" s elapsed";
        timer=setTimeout(poll,850);
      }
    }catch(e){if(g===generation)showError(e)}
  };
  await poll();await list();
}
$("new").onclick=fresh;$("menu").onclick=()=>document.body.classList.toggle(innerWidth<=760?"rail-open":"rail-off");
function openLibrary(){closeRail();$("library").showModal()}
$("browse").onclick=openLibrary;
$("select-all").onclick=()=>{
  if(selected||pending)resetChat();
  sources=[...accession];showSelection();$("feedback").textContent="";
};
$("study-done").onclick=()=>{$("library").close();$("prompt").focus()};

$("file").onchange=e=>{addSources(e.target.files);e.target.value=""};
$("prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!$("send").disabled)$("composer").requestSubmit()}};
$("composer").ondragover=e=>e.preventDefault();
$("composer").ondrop=e=>{e.preventDefault();if(!selected&&!pending)addSources(e.dataTransfer.files)};
async function askChat(question,preview,cohort){
  const g=generation;
  pending=true;toggleControls();$("feedback").textContent="Reading the study data…";
  try{
    const c=await api("/api/chats/"+selected+"/ask",{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,preview,cohort})
    });
    if(g!==generation)return;
    if(!preview)$("prompt").value="";
    render(c);
    $("scroll").scrollTop=$("scroll").scrollHeight;
  }catch(err){if(g===generation)showError(err)}
  finally{if(g===generation){pending=false;toggleControls()}}
}
$("composer").onsubmit=async e=>{
  e.preventDefault();if(pending)return;
  const msg=$("prompt").value.trim(),g=generation;
  let instruction=msg, remote=null;
  if(!selected){
    try{
      const parsed=parseStudyRequest(msg);
      instruction=parsed.text;
      const ids=parsed.ids;
      if(ids.some(id=>!accession.includes(id))){
        if(ids.length!==1||sources.length)throw Error("Inspect an unregistered GEO study on its own.");
        remote=ids[0];
      }else if(ids.length){
        if(new Set([...sources,...ids]).size>4)throw Error("Choose up to four studies.");
        addSources(ids);
      }
    }catch(err){showError(err);return}
  }
  if(!selected&&!sources.length&&!remote){$("feedback").textContent="Choose a study, drop a file or paste a GEO series link.";return}
  if(selected){if(msg)await askChat(msg);return}
  pending=true;toggleControls();$("feedback").textContent="Inspecting source file…";
  try{
    const args=new URLSearchParams({mode:$("mode").value,prompt:instruction});
    const inputs=new FormData();
    if(remote)inputs.append("series",remote);
    for(const item of sources)inputs.append(typeof item==="string"?"study":"files",item);
    const c=await api("/api/chats/batch?"+args,{method:"POST",body:inputs});
    if(g!==generation){await list();return}
    $("prompt").value="";await openChat(c.id);
  }catch(err){if(g===generation)showError(err)}finally{if(g===generation){pending=false;toggleControls()}}
};
fresh();

// Draw a decorative expression strip for each library entry.
function fingerprint(index){
  const strip=el("span",undefined,"strip");
  strip.style.color=["#126858","#00877b","#c16c35","#3472b8"][index];
  strip.setAttribute("aria-hidden","true");
  for(let i=0;i<11;i++){
    const bar=el("b");
    bar.style.height=8+Math.abs(Math.sin((i+1)*(index+1.37)))*22+"px";
    strip.append(bar);
  }
  return strip;
}

function drawHelix(){
  const svg=$("helix");
  const dot=(x,y,r,opacity,color)=>{
    const node=document.createElementNS(svg.namespaceURI,"circle");
    for(const [key,value] of Object.entries({cx:x,cy:y,r,opacity,fill:color}))node.setAttribute(key,value);
    svg.append(node);
  };
  for(let i=0;i<89;i++){
    const x=i*6,phase=x/54+.15,mid=155-x*.23;
    for(let strand of [-1,1]){
      const depth=(1+strand*Math.cos(phase))/2;
      const y=mid+strand*Math.sin(phase)*66;
      const ink=strand===1?"#006756":"#b86922";
      for(let j=0;j<6;j++)dot(x+j*1.5,y+j*4,1.1+depth*(2-j*.24),(.4+depth*.6)*(1-j*.14)*Math.min(1,x/85),ink);
    }
    if(i%3===0)for(let j=-6;j<=6;j++)dot(x,mid+Math.sin(phase)*9*j,1.15,.36,"#417d65");
  }
}
drawHelix();
$("drop").onclick=()=>$("file").click();
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("over")};
$("drop").ondragleave=()=>$("drop").classList.remove("over");
$("drop").ondrop=e=>{e.preventDefault();$("drop").classList.remove("over");if(!pending)addSources(e.dataTransfer.files)};
$("all").onclick=()=>{if(!pending){sources=accession.every(id=>sources.includes(id))?[]:[...accession];showSelection()}};

function providerLabel(mode){
  return {local_qwen:"Local Qwen",live_gemini:"Gemini",live_groq:"Groq",simulated_groq:"Simulation",local_fallback:"Local summary",inspection_only:"Inspection only"}[mode]||mode;
}
function renderWorkflow(target,c){
  const stages=el("ol",undefined,"stages");
  const preparing=c.events.some(name=>/validate_exports|clean_arrays|package_files/.test(name));
  const active=c.status==="BLOCK"?0:c.can_retry?1:c.decision?(c.delivery?3:2):c.inspection?(preparing?2:1):0;
  ["Inspect","Map fields","Prepare","Export"].forEach((text,i)=>{
    stages.append(el("li",(i<active?"✓ ":i+1+"  ")+text,i===active?"current":i<active?"done":""));
  });
  target.append(stages);
  if(!c.inspection)return;
  if(c.comparison?.length){
    const before=c.comparison.at(-1).before;
    const source=el("div",undefined,"source-result");
    source.append(el("strong","Before"),el("span",before.samples.toLocaleString()+" source arrays · "+before.probes.toLocaleString()+" probes"));
    if(before.unresolved_labels)source.append(el("small",before.unresolved_labels+" pCR results missing or undocumented"));
    target.append(source);
  }
  if(c.status==="plan"||c.can_retry)showFieldEvidence(target,c);
}
function showDelivery(target,c){
  if(c.delivery){
    const box=el("section",undefined,"delivery");
    box.id="after-result";
    box.setAttribute("aria-live","polite");
    const link=el("a","Download package");
    link.href="/api/chats/"+c.id+"/package";link.download="TRACE-intake.zip";
    const manifest=el("a","Download manifest");
    manifest.href="/api/chats/"+c.id+"/files/experiment_manifest.json";
    const labels=[...new Set(c.delivery.studies.map(item=>providerLabel(item.provider)))];
    showOutcome(box,c,labels);
    box.append(link,manifest);
    for(const failure of new Set(c.delivery.studies.flatMap(item=>item.fallback)))box.append(el("p",failure,"meta"));
    target.append(box);
    if(c.delivery.questions.length)target.append(details("Questions for the next reviewer",c.delivery.questions));
  }
  showFieldEvidence(target,c);
}
function showFieldEvidence(target,c){
  const facts=c.combined?Object.values(c.inspection):[c.inspection];
  for(const f of facts){
    const pane=el("details",undefined,"mapping");
    pane.open=facts.length===1&&(c.status==="plan"||!!c.delivery&&!c.combined);
    const summary=el("summary",(c.delivery?"Source · ":"")+f.study_id+"   ·   "+f.sample_count+" arrays   ·   "+f.expression.feature_count.toLocaleString()+" probes");
    pane.append(summary);
    if(f.discovery){
      const d=f.discovery;
      pane.append(el("p","Scientific relevance · "+d.relevance+" · Technical review required","attention"));
      pane.append(details("Evidence",Object.entries(d.evidence).map(([k,v])=>k+" · "+v.join(" / "))));
      if(d.missing.length)pane.append(el("p","Missing evidence · "+d.missing.join(", ")));
      pane.append(details("Unapproved suggestions",d.candidates.map(x=>x.field+" → "+x.target+" · "+x.method+" "+x.score+" "+x.contradictions.join(", ")+(x.observed_codes?" · raw "+JSON.stringify(x.observed_codes):""))));
    }
    if(f.documented_sample_count&&f.sample_count!==f.documented_sample_count)
      pane.append(el("p","The study describes "+f.documented_sample_count+" samples. Confirm which records belong to this cohort.","attention"));
    const verified=c.delivery?.studies.find(item=>item.study===f.study_id);
    if(verified){
      pane.append(el("p",[providerLabel(verified.provider),verified.model].filter(Boolean).join(" · "),"meta"));
      if(verified.tool_calls.length)pane.append(details("Recorded tool sequence",verified.tool_calls));
    }
    const aliases=verified?Object.fromEntries(Object.entries(verified.mappings).map(([key,val])=>[key,val.source_field])):f.reviewed_alias_matches;
    pane.append(el("p",verified?"Applied mappings":"Candidate fields from the reviewed dictionary","meta"));
    if(!Object.keys(aliases).length)pane.append(el("p","No verified field links. A reviewed dictionary is required."));
    for(const [key,field] of Object.entries(aliases)){
      const row=el("div",undefined,"maprow");
      row.append(el("span",field),el("strong",clinicalLabels[key]||key));
      const codes=el("div");
      for(const [raw,count] of Object.entries(f.code_counts[field]||{})){
        if(!count)continue;
        const converted=verified?.mappings[key]?.values?.[raw.trim().toLowerCase()];
        const label=raw==="field_absent"?"Absent":raw||"Blank";
        codes.append(el("span",label+" ("+count+")"+(verified?" → "+(converted??"Unresolved"):""),verified&&converted==null?"attention":""));
      }
      row.append(codes);pane.append(row);
    }
    if(f.unresolved_outcome_samples){
      const count=f.unresolved_outcome_samples;
      const action=verified?(c.combined?"These rows were excluded.":"These rows were kept with a blank pCR result.") :accession.includes(f.study_id)?"Mapping keeps these rows with blank results. Cleaning excludes them.":"These values stay blank.";
      pane.append(el("p",count+" rows have a missing or undocumented pCR value. "+action,"attention"));
    }
    if(verified)for(const [id,item] of Object.entries(verified.sources)){
      if(!item.url?.startsWith("https://"))continue;
      const link=el("a",id);link.href=item.url;link.target="_blank";link.rel="noopener noreferrer";pane.append(link);
    }
    target.append(pane);
  }
}
api("/api/capabilities").then(config=>{
  const mode=$("mode");
  for(const option of Array.from(mode.options)){
    if(!config.modes.includes(option.value))option.remove();
  }
  if(!selected && !config.modes.includes("auto"))mode.value="cloud";
  toggleControls();
}).catch(showError);

function parseStudyRequest(message){
  const ids=new Set();
  const text=message.replace(/https?:\/\/[^\s]+/gi,raw=>{
    const url=new URL(raw.replace(/[.,،)]+$/,""));
    let id;
    if(["www.ncbi.nlm.nih.gov","ncbi.nlm.nih.gov"].includes(url.hostname)&&url.pathname.startsWith("/geo/")){
      id=url.searchParams.get("acc")||url.searchParams.get("term");
    }else if(url.hostname==="ftp.ncbi.nlm.nih.gov"&&url.pathname.startsWith("/geo/series/")){
      id=url.pathname.match(/\/(GSE\d+)\//i)?.[1];
    }
    if(!/^GSE[1-9]\d{0,8}$/i.test(id||""))throw Error("Use an NCBI GEO series link or an accession like GSE41998.");
    ids.add(id.toUpperCase());
    return "";
  }).trim();
  if(!sources.length||ids.size)for(const match of text.matchAll(/\bGSE[1-9]\d{0,8}\b/gi))ids.add(match[0].toUpperCase());
  return {text:/^GSE\d+$/i.test(text)?"":text,ids:[...ids]};
}

function preparationOptions(target,c){
  const panel=el("section",undefined,"choices");
  panel.append(el("h2",c.can_retry?"Resume this run":"Choose an output"));
  function option(title,description,project,primary){
    const area=el("div",undefined,"choice");
    const button=el("button",title,"prepare-button");
    button.type="button";
    if(primary)button.id="run-preprocessing";
    button.onclick=async()=>{
      if(pending)return;
      const g=generation;
      pending=true;toggleControls();
      try{
        await api("/api/chats/"+c.id+"/run"+(project?"?scope=project":""),{method:"POST"});
        if(g===generation)await openChat(c.id);
      }catch(error){if(g===generation)showError(error)}
      finally{if(g===generation){pending=false;toggleControls()}}
    };
    area.append(button,el("p",description));
    panel.append(area);
  }
  const full=c.combined||accession.includes(c.study);
  if(c.can_retry){
    option("Retry "+(c.combined?"cleaning":"mapping"),"Reuse the last verified checkpoint.",c.combined,true);
  }else{
    if(full)option("Clean & normalize","Exclude missing outcomes, low-quality arrays and duplicates. Normalize expression on the project’s 22,215 probes.",true,true);
    if(!c.combined)option("Map fields only","Keep all "+c.inspection.sample_count+" rows and original expression values. Add standardized fields where supported.",false,!full);
  }
  panel.append(el("small",c.mode==="demo"?"Simulation uses scripted replies. Python still processes your file.":"Original files stay unchanged. Results are saved separately."));
  target.append(panel);
}
function eventLabel(event){
  const parts=event.split(" · ");
  const key=parts.pop();
  return [...parts,steps[key]||key].join(" · ");
}
function showProgress(target,c){
  const panel=el("section",undefined,"progress-panel");
  panel.setAttribute("role","status");
  const events=c.events||[];
  const last=events.at(-1)||"";
  const [study,step]=last.includes(" · ")?last.split(" · "):["",last];
  const queued=c.status==="queued"&&!last;
  const provider=events.findLast(e=>/local_qwen|live_gemini|live_groq/.test(e));
  const mode=c.mode==="demo"?"Simulation":provider?.endsWith("local_qwen")?"Local Qwen":provider?.endsWith("live_gemini")?"Gemini":provider?"Groq":"";
  panel.append(el("h2",queued?"Waiting for a worker":c.inspection?(c.combined?"Cleaning and normalizing":"Mapping fields"):"Inspecting source data"));
  panel.append(el("p",[study,steps[step]||step||"Your request is queued"].filter(Boolean).join(" · "),"busy"));
  const recent=el("ol",undefined,"recent-events");
  for(const entry of events.slice(-5,-1))recent.append(el("li",eventLabel(entry)));
  panel.insertBefore(recent,panel.querySelector(".busy"));
  panel.append(el("progress"));
  if(c.started_at&&c.inspection){
    const clock=el("span","","duration");clock.id="elapsed";
    panel.append(clock);
  }
  panel.append(el("p",[mode,"You can leave this page and reopen the run from Recent intakes."].filter(Boolean).join(" · "),"meta"));
  target.append(panel);
}
function showOutcome(box,c,labels){
  const delivery=c.delivery;
  const count=delivery.counts;
  const mapping=!c.combined;
  const before=c.comparison.at(-1).before;
  box.append(el("h2",mapping?"After · Fields mapped":"After · Cleaned dataset"));
  if(c.elapsed_seconds!=null)box.append(el("span","Completed in "+c.elapsed_seconds+" s","duration"));
  const description=mapping?"All "+before.samples+" rows were kept. Expression values are unchanged.":before.samples+" source arrays → "+count.samples+" retained · "+count.probes.toLocaleString()+" normalized probes";
  box.append(el("p",description,"outcome-title"));
  if(mapping){
    const after=c.comparison[0].after;
    const links=Object.keys(delivery.studies[0].mappings).length;
    box.append(el("p",links+" fields mapped. "+(after?.unresolved_labels!=null?(after.samples-after.unresolved_labels)+" pCR labels assigned, "+after.unresolved_labels+" left blank.":"No verified pCR mapping available.")));
  }else{
    const items=el("div",undefined,"exclusions");
    const reasons={"pCR outcome missing":"without a verified outcome","low-quality array":"low-quality arrays","extra array from same patient (kept one)":"repeat arrays"};
    for(const [reason,total] of Object.entries(count.exclusions||{})){
      items.append(el("span",total+" "+(reasons[reason]||reason)));
    }
    box.append(items);
  }
  box.append(el("p",labels.join(", ")+" · "+delivery.questions.length+" open questions","meta"));
}

