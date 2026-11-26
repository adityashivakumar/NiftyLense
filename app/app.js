const state={symbol:"^NSEI",period:"6mo",market:null,forceRefresh:false};
const $=(selector)=>document.querySelector(selector);
const fmt=(value,digits=2)=>value!==null&&value!==""&&Number.isFinite(Number(value))?new Intl.NumberFormat("en-IN",{minimumFractionDigits:digits,maximumFractionDigits:digits}).format(Number(value)):"—";
const fmtCompact=(value)=>{const n=Number(value);if(!Number.isFinite(n))return"—";if(n>=1e7)return`${(n/1e7).toFixed(2)} Cr`;if(n>=1e5)return`${(n/1e5).toFixed(2)} L`;return new Intl.NumberFormat("en-IN",{maximumFractionDigits:0}).format(n)};
const prettyDate=(value,options={day:"2-digit",month:"short",year:"numeric"})=>{const d=new Date(`${value}T00:00:00`);return Number.isNaN(d.getTime())?value:new Intl.DateTimeFormat("en-IN",options).format(d)};
function notify(message){const toast=$("#toast");toast.textContent=message;toast.classList.add("show");clearTimeout(notify.timer);notify.timer=setTimeout(()=>toast.classList.remove("show"),3800)}
async function getJSON(url){if(state.forceRefresh&&url.startsWith("/api/")&&!url.includes("refresh="))url+=`${url.includes("?")?"&":"?"}refresh=true`;const response=await fetch(url);const body=await response.json().catch(()=>({detail:"The API returned an unreadable response."}));if(!response.ok)throw new Error(body.detail||`Request failed (${response.status})`);return body}
function setConnection(ok,text){$("#connectionText").textContent=text;$(".pulse-dot").classList.toggle("error",!ok)}
function renderMarket(data){state.market=data;$("#liveBadge").textContent=data.stale?"CACHED DATA":"LATEST DAILY";const last=data.latest,prev=data.previous,change=last.close-prev.close,percent=prev.close?change/prev.close*100:0;const signed=`${change>=0?"+":""}${fmt(change)} (${percent>=0?"+":""}${fmt(percent)}%)`;
$("#selectedName").textContent=data.name.toUpperCase();$("#selectedTicker").textContent=data.symbol;$("#currentPrice").textContent=fmt(last.close);$("#currentChange").textContent=`${signed} vs previous close`;$("#currentChange").className=`summary-change ${change>=0?"up":"down"}`;
$("#openValue").textContent=fmt(last.open);$("#highValue").textContent=fmt(last.high);$("#lowValue").textContent=fmt(last.low);$("#volumeValue").textContent=Number(last.volume)>0?fmtCompact(last.volume):"—";
$("#sessionDate").textContent=prettyDate(last.date);$("#updatedAt").textContent=`RETRIEVED ${data.retrieved_at?new Date(data.retrieved_at).toLocaleTimeString("en-IN",{timeZone:"Asia/Kolkata",hour:"2-digit",minute:"2-digit"}):"—"} IST · SESSION ${data.age_days} CALENDAR DAY(S) OLD`;
const cacheLabel=data.stale?"STALE DISK FALLBACK":data.cache_status==="fresh_process_cache"?"REUSED FETCH":data.cache_status==="disk_cache"?"LOCAL DISK CACHE":data.cache_status==="disk_cache_timestamp_inferred"?"DISK CACHE · TIME INFERRED":"PROVIDER FETCH";$("#providerStatus").textContent=`SOURCE · ${data.source.toUpperCase()} · ${cacheLabel}`;$("#watchNifty").textContent=state.symbol==="^NSEI"?fmt(last.close):$("#watchNifty").textContent;$("#watchBank").textContent=state.symbol==="^NSEBANK"?fmt(last.close):$("#watchBank").textContent;
if(state.symbol==="^NSEI"){$("#watchNiftyChange").textContent=signed;$("#watchNiftyChange").className=`watch-change ${change>=0?"up":"down"}`}else{$("#watchBankChange").textContent=signed;$("#watchBankChange").className=`watch-change ${change>=0?"up":"down"}`}
const series=data.history;renderChart(series);$("#chartChange").textContent=`${series.length} sessions · ${data.period}`;setConnection(true,data.stale?"Using cached market data":"Market data connected");loadAnalysis()}
function renderChart(rows){const svg=$("#priceChart");if(!rows?.length){svg.innerHTML='<text x="50%" y="50%" text-anchor="middle" class="chart-empty">No market observations returned.</text>';return}
const w=1000,h=300,left=8,right=8,top=13,bottom=15;const vals=rows.map(d=>Number(d.close)).filter(Number.isFinite);if(vals.length<2){svg.innerHTML='<text x="50%" y="50%" text-anchor="middle" class="chart-empty">Not enough verified data for a chart.</text>';return}
const min=Math.min(...vals),max=Math.max(...vals),span=max-min||Math.max(Math.abs(max)*.01,1),y=(v)=>top+(max-v)/span*(h-top-bottom),x=(i)=>left+i/(vals.length-1)*(w-left-right);
const points=rows.map((d,i)=>`${x(i).toFixed(2)},${y(Number(d.close)).toFixed(2)}`).join(" ");const area=`${left},${h-bottom} ${points} ${w-right},${h-bottom}`;
const grid=[0,1,2,3].map(i=>{const gy=top+(h-top-bottom)*i/3;return`<line class="chart-grid" x1="${left}" y1="${gy}" x2="${w-right}" y2="${gy}"/>`}).join("");
svg.innerHTML=`<defs><linearGradient id="areaFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#aa9aba" stop-opacity=".22"/><stop offset="1" stop-color="#aa9aba" stop-opacity=".01"/></linearGradient></defs>${grid}<polygon class="chart-area" points="${area}"/><polyline class="chart-line" points="${points}"/><circle class="chart-point" cx="${x(vals.length-1)}" cy="${y(vals.at(-1))}" r="4"/>`;
const stride=Math.max(1,Math.floor(rows.length/5));const labels=rows.filter((_,i)=>i%stride===0).slice(0,5).map(d=>prettyDate(d.date,{month:"short",day:"numeric"}));while(labels.length<5)labels.push("");$("#chartAxis").innerHTML=labels.map(v=>`<span>${v}</span>`).join("");
svg.onpointermove=(event)=>{const bounds=svg.getBoundingClientRect(),index=Math.max(0,Math.min(rows.length-1,Math.round((event.clientX-bounds.left)/bounds.width*(rows.length-1)))),point=rows[index],tip=$("#chartTooltip");tip.style.display="block";tip.style.left=`${(index/(rows.length-1))*100}%`;tip.style.top=`${Math.max(3,((y(Number(point.close))/h)*100))}%`;tip.textContent=`${prettyDate(point.date)} · ${fmt(point.close)}`};svg.onpointerleave=()=>$("#chartTooltip").style.display="none"}
async function loadMarket(){const url=`/api/market?symbol=${encodeURIComponent(state.symbol)}&period=${state.period}`;try{const data=await getJSON(url);renderMarket(data);loadForecast(false)}catch(error){setConnection(false,"Market data unavailable");$("#priceChart").innerHTML=`<text x="50%" y="46%" text-anchor="middle" class="chart-empty">${escapeHTML(error.message)}</text><text x="50%" y="58%" text-anchor="middle" class="chart-empty">Check the API connection, then refresh.</text>`;$("#currentChange").textContent="No verified market response";notify(error.message)}}
async function loadForecast(manual=true){const button=$("#runForecast");if(manual){button.disabled=true;button.innerHTML="Fitting model <span>…</span>"}try{const result=await getJSON(`/api/forecast?symbol=${encodeURIComponent(state.symbol)}`);const pred=result.forecast,trend=pred.predicted_return>=0?"UP":"DOWN";$("#forecastResult").innerHTML=`<div class="forecast-live"><div><span>ESTIMATED NEXT CLOSE · ${escapeHTML(pred.target_date||"DATE TBD")}</span><strong>${fmt(pred.predicted_close)}</strong><small>Empirical 80% interval · ${fmt(pred.lower_80_percent)} – ${fmt(pred.upper_80_percent)}</small></div><div class="forecast-direction">${trend}<br>${pred.predicted_return>=0?"+":""}${fmt(pred.predicted_return*100)}%<span>RIDGE · PRICE ONLY</span></div></div><p class="forecast-interval-note">${escapeHTML(pred.prediction_interval_method)} · holdout residual n=${pred.interval_residual_observations} · ${result.data_stale?"STALE DISK DATA":result.cache_status}.</p>`;
const m=result.holdout_metrics,b=result.baseline_metrics;$("#metricsRow").innerHTML=`<div><span>MAE · POINTS</span><b>${fmt(m.mae)}</b></div><div><span>RMSE · POINTS</span><b>${fmt(m.rmse)}</b></div><div><span>BASELINE MAE</span><b>${fmt(b.mae)}</b></div><div><span>MAPE</span><b>${fmt(m.mape,2)}%</b></div><div><span>DIRECTION HIT</span><b>${fmt(m.directional_accuracy*100,1)}%</b></div>`;if(manual)notify("Forecast fitted using the latest available daily history.")}catch(error){$("#forecastResult").innerHTML=`<div class="forecast-empty"><span class="forecast-spark">!</span><span>${escapeHTML(error.message)}</span></div>`;if(manual)notify(`Forecast unavailable: ${error.message}`)}finally{button.disabled=false;button.innerHTML='Run forecast <span>↗</span>'}}
async function loadNews(){const list=$("#newsList");try{const data=await getJSON(`/api/news?symbol=${encodeURIComponent(state.symbol)}`);$("#newsProvider").textContent=data.source.toUpperCase();if(!data.items.length){list.innerHTML=`<div class="news-empty">${escapeHTML(data.message||"No matching business headlines were returned. This can also reflect source coverage limits.")}</div>`}else{list.innerHTML=data.items.slice(0,4).map(item=>`<a class="news-item" href="${escapeHTML(item.url)}" target="_blank" rel="noopener noreferrer"><span class="news-time">${escapeHTML(item.time_label)}</span><span class="news-title">${escapeHTML(item.title)}<span class="news-source">${escapeHTML(item.source||item.feed_source||"News")} · FOR ${escapeHTML(item.feature_date)}</span></span></a>`).join("")}const status=data.pending_count?`${data.pending_count} HEADLINES · NEXT SESSION PENDING`:`${data.items.length} HEADLINES · NEXT-SESSION ALIGNED`;$("#newsStatus").textContent=data.items.length?`${data.stale?"CACHED · ":""}${status}`:(data.stale?"CACHED · NO MATCHING HEADLINES":"Coverage depends on upstream news availability")}catch(error){list.innerHTML=`<div class="news-empty">Headlines unavailable: ${escapeHTML(error.message)}. Market forecasts do not depend on news.</div>`;$("#newsStatus").textContent="News sources unavailable"}}
const pct=(value)=>`${fmt(Number(value)*100,1)}%`;
const pValue=(value)=>value==null?"—":Number(value)<0.001?"<0.001":fmt(value,3);
function renderTechnical(data){
if(!data)return;
$("#technicalAsOf").textContent=`DAILY · ${escapeHTML(data.as_of)}`;
$("#technicalNote").textContent=data.interpretation_note;
$("#driverList").innerHTML=data.signals.map(signal=>`<div class="driver-item ${escapeHTML(signal.state)}"><span>${escapeHTML(signal.name)}</span><b>${escapeHTML(signal.value)}</b><small>${escapeHTML(signal.detail)}</small></div>`).join("");
const renderLevels=(items,kind)=>items.length?items.map(item=>`<div class="reference-level"><b>${fmt(item.level)}</b><span>${item.touches} confirmed touch${item.touches===1?"":"es"} · ${fmt(item.distance_percent,2)}% away · ${prettyDate(item.last_confirmed,{day:"2-digit",month:"short"})}</span></div>`).join(""):'<div class="reference-empty">No confirmed nearby swing reference in available history.</div>';
$("#supportLevels").innerHTML=renderLevels(data.support_resistance.support,"support");
$("#resistanceLevels").innerHTML=renderLevels(data.support_resistance.resistance,"resistance");
$("#levelMethod").textContent=data.support_resistance.unavailable_reason||data.support_resistance.method;
const range=data.historical_range;
$("#historicalRange").innerHTML=`<b>${fmt(range.lower_10_percentile)}</b><span>to</span><b>${fmt(range.upper_90_percentile)}</b>`;
$("#anomalyStatus").textContent=data.anomaly.robust_z_score==null?"Recent-move anomaly score unavailable":`${data.anomaly.status==="unusual"?"UNUSUAL MOVE FLAG":"WITHIN RECENT RANGE"} · robust z ${fmt(data.anomaly.robust_z_score,2)} · ${range.observations} return observations`;
const flow=data.flow_proxies||{};$("#flowProxy").innerHTML=flow.status==="available_proxy"?`<b>SUPPLY / DEMAND · OHLCV PROXIES ONLY</b><span>Normalized 20-session OBV net flow: ${fmt(flow.obv_net_flow_ratio_20*100,1)}% · price-volume trend: ${fmt(flow.price_volume_trend_percent_20,3)}% · ${flow.observations} nonzero-volume sessions.</span><small>${escapeHTML(flow.method)} No future order flow is forecast.</small>`:`<b>SUPPLY / DEMAND · NOT OBSERVED</b><span>${escapeHTML(flow.method||"Provider volume unavailable; no flow proxy can be calculated.")} No future order flow is forecast.</span>`;
}
function payoffLegDefinitions(){
const structure=$("#payoffStructure").value;
if(structure==="long_call")return[{kind:"call",side:"long",label:"Long call"}];
if(structure==="long_put")return[{kind:"put",side:"long",label:"Long put"}];
if(structure==="bull_call_spread")return[{kind:"call",side:"long",label:"Long call"},{kind:"call",side:"short",label:"Short call"}];
return[{kind:"put",side:"long",label:"Long put"},{kind:"put",side:"short",label:"Short put"}]
}
function renderPayoffLegs(){
const definitions=payoffLegDefinitions(),spot=Number($("#payoffSpot").value)||state.market?.latest?.close||0,step=state.symbol==="^NSEBANK"?100:50,atm=spot?Math.round(spot/step)*step:0;
$("#payoffLegs").innerHTML=definitions.map((leg,index)=>{const strike=atm+(index===1?(leg.kind==="call"?step:-step):0);return`<div class="payoff-leg"><b>${leg.label.toUpperCase()}</b><label>Strike<input data-strike type="number" min="0.01" step="any" value="${strike||""}" required></label><label>Assumed premium<input data-premium type="number" min="0" step="any" placeholder="Enter your assumption" required></label></div>`}).join("");
}
function renderPayoffChart(result){
const rows=result.points,values=rows.map(point=>point.profit_loss_points),min=Math.min(...values,0),max=Math.max(...values,0),span=max-min||1,w=600,h=170,pad=14;
const x=index=>pad+index/(rows.length-1)*(w-pad*2),y=value=>pad+(max-value)/span*(h-pad*2),zero=y(0);
const points=rows.map((point,index)=>`${x(index).toFixed(1)},${y(point.profit_loss_points).toFixed(1)}`).join(" ");
const breakeven=[...result.break_even_within_displayed_range.map(value=>fmt(value)),...(result.break_even_regions||[]).map(region=>region.lower===region.upper?fmt(region.lower):`${fmt(region.lower)}–${fmt(region.upper)}`)].join(", ")||"none in displayed range";
$("#payoffResult").innerHTML=`<div class="payoff-chart-meta"><span>${escapeHTML(result.source||"Hypothetical inputs")}</span><span>BREAK-EVEN: ${escapeHTML(breakeven)}</span></div><svg class="payoff-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Hypothetical option expiration payoff chart"><line x1="${pad}" y1="${zero}" x2="${w-pad}" y2="${zero}" class="payoff-zero"/><polyline points="${points}" class="payoff-line"/></svg><div class="payoff-extremes"><span>WORST IN RANGE <b>${fmt(result.worst_case_within_displayed_range)}</b></span><span>BEST IN RANGE <b>${fmt(result.best_case_within_displayed_range)}</b></span></div><p>${escapeHTML(result.valuation)} · ${escapeHTML(result.caveat)}</p>`;
$("#payoffQuoteContext").textContent=result.premium_basis?`${result.premium_basis} · ${result.contract_symbol} · ${result.quote_currency} · expiry ${result.expiry} · provider snapshot ${result.provider_snapshot_at} · multiplier excluded.`:"User-supplied hypothetical premium inputs.";
}
async function submitPayoff(event){
event.preventDefault();
const definitions=payoffLegDefinitions(),fields=[...document.querySelectorAll(".payoff-leg")],legs=definitions.map((definition,index)=>({kind:definition.kind,side:definition.side,strike:Number(fields[index].querySelector("[data-strike]").value),premium:Number(fields[index].querySelector("[data-premium]").value)}));
const target=$("#payoffResult");target.textContent="Calculating hypothetical payoff…";$("#payoffQuoteContext").textContent="";
try{const response=await fetch("/api/options/payoff",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({spot:Number($("#payoffSpot").value),legs})});const result=await response.json();if(!response.ok)throw new Error(result.detail||`Request failed (${response.status})`);renderPayoffChart(result)}catch(error){target.textContent=`Payoff unavailable: ${error.message}`}
}
async function simulateContractPayoff(contractSymbol){
const chain=state.currentOptionsChain;if(!chain?.expiry){notify("No verified contract expiry is selected.");return}
const panel=$("#payoffPanel");panel.open=true;$("#payoffSpot").value=chain.spot||"";$("#payoffQuoteContext").textContent="Fetching current provider quote and calculating expiry payoff…";$("#payoffResult").textContent="Loading verified option quote…";
try{const response=await fetch("/api/options/contract-payoff",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({symbol:chain.symbol,expiry:chain.expiry,contract_symbol:contractSymbol,side:"long"})});const result=await response.json();if(!response.ok)throw new Error(result.detail||`Request failed (${response.status})`);$("#payoffStructure").value=result.legs[0].kind==="call"?"long_call":"long_put";renderPayoffLegs();const leg=document.querySelector(".payoff-leg");leg.querySelector("[data-strike]").value=result.legs[0].strike;leg.querySelector("[data-premium]").value=result.legs[0].premium;renderPayoffChart(result)}catch(error){$("#payoffResult").textContent=`Live-contract payoff unavailable: ${error.message}`;$("#payoffQuoteContext").textContent="No payoff was generated from a missing or unverified quote."}
}
function renderSyllabus(data){
$("#syllabusStatus").textContent=`${data.modules.length} modules · ${data.labs.length} prescribed labs`;
$("#syllabusModules").innerHTML=data.modules.map(module=>`<article class="syllabus-module"><div><span>${escapeHTML(module.id)}</span><b>${escapeHTML(module.title)}</b><i class="coverage-${escapeHTML(module.status)}">${escapeHTML(module.status.replaceAll("_"," "))}</i></div><p>${module.covered.map(item=>escapeHTML(item)).join(" · ")}</p>${module.gaps.length?`<small>GAPS: ${module.gaps.map(item=>escapeHTML(item)).join(" ")}</small>`:""}<small class="evidence">EVIDENCE: ${module.evidence.map(item=>escapeHTML(item)).join(" · ")}</small></article>`).join("");
$("#syllabusLabs").innerHTML=`<h3>PART A · LAB PROGRAMS</h3>${data.labs.map(lab=>`<div class="syllabus-lab"><span>LAB ${String(lab.number).padStart(2,"0")}</span><b>${escapeHTML(lab.topic)}</b><i class="coverage-${escapeHTML(lab.status)}">${escapeHTML(lab.status.replaceAll("_"," "))}</i><small>${escapeHTML(lab.evidence)}</small></div>`).join("")}<h3>COURSE OUTCOMES</h3>${data.outcomes.map(outcome=>`<div class="syllabus-outcome"><b>${escapeHTML(outcome.id)} · ${escapeHTML(outcome.coverage.replaceAll("_"," "))}</b><span>${escapeHTML(outcome.outcome)}</span><small>${escapeHTML(outcome.evidence)}</small></div>`).join("")}${data.addendum_features?`<h3>PRD ADDENDUM · F1–F11 FEATURE COVERAGE</h3>${data.addendum_features.map(feature=>`<div class="syllabus-outcome"><b>${escapeHTML(feature.id)} · ${escapeHTML(feature.name)} · ${escapeHTML(feature.status.replaceAll("_"," "))}</b><small>${escapeHTML(feature.evidence)}</small></div>`).join("")}`:""}`;
}
async function loadSyllabus(){try{renderSyllabus(await getJSON("/api/syllabus"))}catch(error){$("#syllabusStatus").textContent=`Course map unavailable: ${error.message}`}}
function renderScenarios(data){
const freshness=$("#analysisFreshness");freshness.textContent=data.data_stale?`STALE CACHED · ${escapeHTML(data.latest_session)}`:`DAILY · ${escapeHTML(data.latest_session)} · age ${data.age_days}d`;freshness.classList.toggle("stale",data.data_stale||data.age_days>4);
$("#scenarioMethod").textContent=`${data.sample_window} sessions matching current ${data.volatility.regime} volatility conditions · ${prettyDate(data.sample_start)} – ${prettyDate(data.sample_end)} · Historical frequency, not a calibrated forward probability.`;
const descriptions=[["up","Meaningful up move", "up"],["down","Meaningful down move","down"],["range","Contained / range move","range"],["high_volatility","Large absolute move","volatile"]];
$("#scenarioList").innerHTML=descriptions.map(([key,label,klass])=>{const item=data.scenarios[key];return`<div class="scenario-row ${klass}"><div class="scenario-label"><i></i><span>${label}</span></div><div class="scenario-meter"><span style="width:${Math.max(1,Math.min(100,item.probability*100))}%"></span></div><strong>${pct(item.probability)}</strong><small>95% range ${pct(item.confidence_low)}–${pct(item.confidence_high)} · n=${item.observations}</small></div>`}).join("");
$("#volatilityRegime").innerHTML=`<span class="regime-dot ${data.volatility.regime==="elevated"?"elevated":""}"></span><span><b>${escapeHTML(data.volatility.regime.toUpperCase())} VOLATILITY</b> · ${fmt(data.volatility.daily_percent,2)}% daily σ · ${fmt(data.volatility.annualized_percent,1)}% annualized historical σ</span>`;
const level=data.levels;const cells=[["SPOT REFERENCE",data.spot],["EXPECTED MOVE · 1σ",level.expected_move_points],["UPSIDE TARGET REF.",level.upper_one_sigma],["DOWNSIDE TARGET REF.",level.lower_one_sigma],["BULLISH STOP / INVALIDATION REF.",level.bullish_invalidation_reference],["BEARISH STOP / INVALIDATION REF.",level.bearish_invalidation_reference]];
$("#levelGrid").innerHTML=cells.map(([label,value])=>`<div><span>${label}</span><b>${fmt(value)}</b></div>`).join("");
$("#scenarioCaveat").textContent=`${data.probability_caveat} ${data.scenarios.high_volatility_note} Level basis: ${level.basis}. These are analytical references, not order instructions.`;
const ladder=data.strike_ladder;$("#strikeAssumption").textContent=`${state.symbol==="^NSEBANK"?"BANK NIFTY":"NIFTY 50"} · ${ladder.step_reference}-point arithmetic only`;
$("#strikeRows").innerHTML=ladder.strikes.map(row=>`<tr class="${row.call_moneyness==="ATM"?"atm":""}"><td class="money ${row.put_moneyness.toLowerCase()}">${row.put_moneyness}</td><td class="strike-number">${fmt(row.strike,0)}</td><td class="money ${row.call_moneyness.toLowerCase()}">${row.call_moneyness}</td></tr>`).join("");
renderTechnical(data.technical_context);
if(state.payoffSymbol!==state.symbol){state.payoffSymbol=state.symbol;$("#payoffStructure").value="long_call";$("#payoffSpot").value=data.spot;renderPayoffLegs()}
else{$("#payoffSpot").value=data.spot}
}
function renderOptionChain(chain){
const status=$("#chainStatus"),summary=chain.summary||{},available=chain.status==="available",replay=chain.status==="replay";
status.innerHTML=`<span class="chain-icon">${available?"✓":"—"}</span><span><b>${replay?"Historical option-chain replay · not current":available?`${escapeHTML(chain.symbol)} · ${escapeHTML(chain.expiry)} · contracts returned`:"Option chain unavailable for this ticker/expiry"}</b><small>${escapeHTML(chain.provider||"Yahoo Finance via yfinance")} · ${escapeHTML(chain.delay_status||chain.data_status||"status unknown")}</small>${chain.as_of?`<small>API snapshot ${escapeHTML(new Date(chain.as_of).toLocaleString("en-IN",{timeZone:"Asia/Kolkata"}))} IST · ${escapeHTML(chain.cache_status||"cache status unknown")} · age ${fmt(chain.cache_age_seconds,0)}s</small>`:""}${chain.spot!=null?`<small>Underlying daily close ${fmt(chain.spot)} · ${escapeHTML(chain.spot_as_of||"session date unknown")}</small>`:""}<small>${escapeHTML(chain.reason||"No provider chain response.")}</small>${chain.quote_freshness?`<small>${escapeHTML(chain.quote_freshness)}</small>`:""}</span>`;
const expiries=chain.available_expiries||[],expirySelect=$("#optionsExpiry"),previousExpiry=expirySelect.value||chain.expiry||"";
expirySelect.innerHTML=expiries.length?expiries.map(value=>`<option value="${escapeHTML(value)}">${escapeHTML(value)}</option>`).join(""):'<option value="">No Yahoo expiries</option>';
if(chain.expiry&&expiries.includes(chain.expiry))expirySelect.value=chain.expiry;else if(previousExpiry&&expiries.includes(previousExpiry))expirySelect.value=previousExpiry;
const changes=chain.snapshot_change||{},changeLabel=changes.status==="available"?`OI ${changes.open_interest_change==null?"—":`${changes.open_interest_change>=0?"+":""}${fmtCompact(changes.open_interest_change)}`} · VOL ${changes.volume_change==null?"n/a":`${changes.volume_change>=0?"+":""}${fmtCompact(changes.volume_change)}`} vs ${changes.previous_as_of?.slice(0,10)||"prior snapshot"}`:"Unavailable · no prior local snapshot";
const topOi=(rows)=>rows?.[0]?`${fmt(rows[0].strike)} · ${fmtCompact(rows[0].open_interest)}`:"Unavailable";
$("#chainMetrics").innerHTML=[["PCR · OI",summary.put_call_ratio==null?"Unavailable":fmt(summary.put_call_ratio,3)],["MAX PAIN",summary.max_pain==null?"Unavailable":fmt(summary.max_pain)],["OI-WEIGHTED IV",summary.implied_volatility==null?"Unavailable":pct(summary.implied_volatility)],["ATM STRIKE",summary.atm_strike==null?"Unavailable":fmt(summary.atm_strike)],["TOP CALL OI",topOi(summary.top_call_oi)],["TOP PUT OI",topOi(summary.top_put_oi)],["TOTAL OI",summary.open_interest==null?"Unavailable":fmtCompact(summary.open_interest)],["TOTAL VOLUME",summary.volume==null?"Unavailable":fmtCompact(summary.volume)],["SNAPSHOT OI / VOL Δ",changeLabel]].map(([label,value])=>`<div><span>${label}</span><b>${escapeHTML(value)}</b></div>`).join("");
const rows=[...(chain.calls||[]),...(chain.puts||[])].sort((a,b)=>a.strike-b.strike||a.kind.localeCompare(b.kind));
state.currentOptionsChain=chain;
$("#analyzeStrikes").disabled=!available;
$("#strikeCandidate").textContent=available?"Current provider chain loaded. Set a direction, risk budget and delta filter.":"Strike filtering disabled: this response has no current available provider chain.";
$("#liveChainRows").innerHTML=rows.length?rows.map(row=>`<tr><td class="${row.kind==="call"?"call-kind":"put-kind"}">${row.kind.toUpperCase()}</td><td>${escapeHTML(row.contract_symbol)}</td><td>${fmt(row.strike)}</td><td>${row.bid==null?"—":fmt(row.bid,2)}</td><td>${row.ask==null?"—":fmt(row.ask,2)}</td><td>${row.last_price==null?"—":fmt(row.last_price,2)}</td><td>${row.implied_volatility==null?"—":pct(row.implied_volatility)}</td><td>${row.open_interest==null?"—":fmtCompact(row.open_interest)}</td><td>${row.volume==null?"—":fmtCompact(row.volume)}</td><td>${row.last_trade_at?escapeHTML(row.last_trade_at):"—"}</td><td>${row.greeks?fmt(row.greeks.delta,3):"—"}</td><td>${row.greeks?fmt(row.greeks.gamma,4):"—"}</td><td>${row.greeks?fmt(row.greeks.theta_per_calendar_day,3):"—"}</td><td>${row.greeks?fmt(row.greeks.vega_per_1pct_volatility,3):"—"}</td><td>${available&&(row.bid>0&&row.ask>=row.bid&&row.ask>0||row.last_price>0)?`<button class="contract-payoff-button" type="button" data-contract-payoff="${escapeHTML(row.contract_symbol)}">Long payoff</button>`:"—"}</td></tr>`).join(""):'<tr><td colspan="15">No verified contracts available for this response.</td></tr>';
$("#greeksMethod").textContent=chain.greeks_method||"Greeks unavailable because no verified option-chain data was returned.";
}
async function loadOptions(refresh=false){
const symbol=state.optionsSymbol||state.symbol,expiry=$("#optionsExpiry").value;
const query=new URLSearchParams({symbol});if(expiry)query.set("expiry",expiry);if(refresh)query.set("refresh","true");
const requestId=state.optionsRequestId=(state.optionsRequestId||0)+1;
try{const chain=await getJSON(`/api/options?${query.toString()}`);if(requestId!==state.optionsRequestId)return;renderOptionChain(chain);loadOptionSnapshots(symbol)}catch(error){if(requestId!==state.optionsRequestId)return;$("#analyzeStrikes").disabled=true;$("#strikeCandidate").textContent=`Strike filter unavailable: ${error.message}`;$("#chainStatus").innerHTML=`<span class="chain-icon">!</span><span><b>Option provider request failed</b><small>${escapeHTML(error.message)}</small></span>`;$("#chainMetrics").innerHTML=[["PCR · OI","Unavailable"],["MAX PAIN","Unavailable"],["MEAN IV","Unavailable"],["TOTAL OI","Unavailable"],["TOTAL VOLUME","Unavailable"],["OI / VOL CHANGE","Unavailable"]].map(([label,value])=>`<div><span>${label}</span><b>${value}</b></div>`).join("");$("#liveChainRows").innerHTML='<tr><td colspan="15">No verified contracts are displayed after a provider error.</td></tr>'}
}
async function loadOptionSnapshots(symbol){try{const data=await getJSON(`/api/options/snapshots?symbol=${encodeURIComponent(symbol)}`),select=$("#optionSnapshot");select.innerHTML='<option value="">No replay selected</option>'+data.snapshots.map(item=>`<option value="${escapeHTML(item.file)}">${escapeHTML(item.expiry)} · ${escapeHTML(item.as_of)}</option>`).join("");$("#replayOptions").disabled=!data.snapshots.length}catch(error){$("#optionSnapshot").innerHTML='<option value="">Snapshot list unavailable</option>';$("#replayOptions").disabled=true}}
async function analyzeStrikeCandidates(){
const chain=state.currentOptionsChain;if(!chain||chain.status!=="available")return;
const button=$("#analyzeStrikes");button.disabled=true;$("#strikeCandidate").textContent="Filtering returned real contracts…";
try{
const query=new URLSearchParams({symbol:chain.symbol,expiry:chain.expiry,direction:$("#candidateDirection").value,risk_budget:$("#candidateBudget").value,desired_abs_delta:$("#candidateDelta").value});
const data=await getJSON(`/api/options/strike-selection?${query}`);
$("#strikeCandidate").innerHTML=data.status==="paper_candidate"?`<b>${escapeHTML(data.kind.toUpperCase())} ${escapeHTML(data.contract_symbol)} · strike ${fmt(data.strike)}</b><br>Premium reference ${fmt(data.premium_reference)} ${escapeHTML(data.quote_currency||"provider currency unknown")} · delta ${fmt(data.delta,3)} · reported IV ${pct(data.implied_volatility)}<br>Underlying expected-move reference ${fmt(data.target_reference)} target / ${fmt(data.stop_reference)} stop · ${escapeHTML(data.expiry)}<br><small>${escapeHTML(data.warning)} ${escapeHTML(data.caveat)}</small>`:`<b>NO CANDIDATE</b><br>${escapeHTML(data.reason||"Provider contracts do not meet the selected filters.")}<br><small>${escapeHTML(data.caveat||"No synthetic options values are generated.")}</small>`;
}catch(error){$("#strikeCandidate").textContent=`Strike filter unavailable: ${error.message}`}finally{button.disabled=state.currentOptionsChain?.status!=="available"}
}
async function loadAnalysis(){try{const data=await getJSON(`/api/analysis?symbol=${encodeURIComponent(state.symbol)}`);renderScenarios(data);loadOptions()}catch(error){$("#analysisFreshness").textContent="ANALYSIS UNAVAILABLE";$("#scenarioMethod").textContent=error.message;$("#driverList").innerHTML=`<div class="news-empty">Technical context unavailable: ${escapeHTML(error.message)}</div>`;loadOptions()}}
function escapeHTML(value){return String(value??"").replace(/[&<>"']/g,char=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]))}
function updateClock(){const now=new Date();$("#marketClock").textContent=`${new Intl.DateTimeFormat("en-IN",{timeZone:"Asia/Kolkata",hour:"2-digit",minute:"2-digit"}).format(now)} IST`}
document.querySelectorAll(".watch-card").forEach(button=>button.addEventListener("click",()=>{document.querySelectorAll(".watch-card").forEach(card=>card.classList.toggle("selected",card===button));state.symbol=button.dataset.symbol;if(!state.optionsSymbol)$("#optionsSymbol").value=state.symbol;$("#forecastResult").innerHTML='<div class="forecast-empty"><span class="forecast-spark">↗</span><span>Loading selected index…</span></div>';loadMarket();loadNews()}));
document.querySelectorAll(".range-tabs button").forEach(button=>button.addEventListener("click",()=>{document.querySelectorAll(".range-tabs button").forEach(tab=>tab.classList.toggle("active",tab===button));state.period=button.dataset.period;loadMarket()}));
$("#refreshButton").addEventListener("click",()=>{state.forceRefresh=true;Promise.all([loadMarket(),loadNews()]).finally(()=>state.forceRefresh=false)});$("#refreshNews").addEventListener("click",()=>{state.forceRefresh=true;loadNews().finally(()=>state.forceRefresh=false)});$("#runForecast").addEventListener("click",()=>loadForecast(true));
$("#payoffStructure").addEventListener("change",renderPayoffLegs);$("#payoffForm").addEventListener("submit",submitPayoff);
$("#optionsSymbol").addEventListener("change",event=>{state.optionsSymbol=event.target.value;$("#optionsExpiry").innerHTML='<option value="">Loading expiries…</option>';loadOptions()});$("#optionsExpiry").addEventListener("change",loadOptions);
$("#liveChainRows").addEventListener("click",event=>{const button=event.target.closest("[data-contract-payoff]");if(button)simulateContractPayoff(button.dataset.contractPayoff)});
updateClock();setInterval(updateClock,30000);loadMarket();loadNews();loadSyllabus();

let livePollTimer=null,marketStatusTimer=null,lastMarketOpen=null;
function activateDashboardTab(name){
if(name==="arima"&&window.location.pathname!=="/arima")history.replaceState(null,"","/arima");
else if(name!=="arima"&&window.location.pathname==="/arima")history.replaceState(null,"","/");
document.body.classList.add("dashboard-tabs-ready");
document.querySelectorAll("[data-dashboard-tab]").forEach(button=>{const active=button.dataset.dashboardTab===name;button.classList.toggle("active",active);button.setAttribute("aria-selected",String(active))});
document.querySelectorAll("[data-dashboard-panel]").forEach(panel=>panel.classList.toggle("dashboard-panel-active",panel.dataset.dashboardPanel===name));
if(name==="chain")loadOptions();
if(name==="levels")loadLevels();
if(name==="signal")loadSignal();
if(name==="paper")loadPaper();
if(name==="models"){loadForecast(false);loadBacktest()}
if(name==="arima")loadTimeSeries()
if(name==="live"){loadLive();loadAlerts()}
}
async function loadLive(){
try{
const data=await getJSON(`/api/live?symbol=${encodeURIComponent(state.symbol)}&interval_seconds=60`);
if(data.price==null)throw new Error(data.provider_error||"No current or cached quote is available.");
const price=Number(data.price),mark=state.market?.latest?.close,change=Number.isFinite(mark)?price-mark:null;
$("#currentPrice").textContent=fmt(price);
$("#openValue").textContent=fmt(data.open);$("#highValue").textContent=fmt(data.high);$("#lowValue").textContent=fmt(data.low);$("#volumeValue").textContent=Number(data.volume)>0?fmtCompact(data.volume):"—";
if(change!==null){$("#currentChange").textContent=`${change>=0?"+":""}${fmt(change)} vs latest daily close`;$("#currentChange").className=`summary-change ${change>=0?"up":"down"}`}
const daily=data.provider_interval==="1d"||/^\d{4}-\d{2}-\d{2}$/.test(data.timestamp||""),stamp=data.timestamp?(daily?prettyDate(data.timestamp,{day:"2-digit",month:"short"}):new Date(data.timestamp).toLocaleString("en-IN",{timeZone:"Asia/Kolkata",hour:"2-digit",minute:"2-digit",day:"2-digit",month:"short"})):"unknown";
const status=data.status||"unknown";$("#liveBadge").textContent=status==="delayed_intraday"?"DELAYED · 5M":status.replaceAll("_"," ").toUpperCase();
$("#providerStatus").textContent=`SOURCE · ${(data.source||"Yahoo Finance").toUpperCase()} · ${status.replaceAll("_"," ").toUpperCase()}`;
$("#updatedAt").textContent=`${daily?"DAILY BAR":"5M BAR"} ${stamp}${data.age_seconds!=null?` · ${daily?`${fmt(Number(data.age_seconds)/3600,1)}h OLD`:`${fmt(Number(data.age_seconds)/60,0)}m OLD`}`:""}`;
$("#sessionDate").textContent=daily?prettyDate(data.timestamp):prettyDate(data.timestamp,{day:"2-digit",month:"short",year:"numeric"});
if(data.warning)$("#technicalNote").setAttribute("title",data.warning);
}catch(error){$("#liveBadge").textContent="QUOTE UNAVAILABLE";$("#providerStatus").textContent="SOURCE · UNAVAILABLE";$("#updatedAt").textContent=error.message}
}
async function syncLivePolling(){
try{
const data=await getJSON("/api/live/status"),open=Boolean(data.is_open);
if(lastMarketOpen!==open){lastMarketOpen=open;loadLive()}
if(open&&!livePollTimer)livePollTimer=setInterval(()=>{loadLive();if(document.querySelector('[data-dashboard-panel="paper"].dashboard-panel-active'))loadPaper()},Math.max(60,Math.min(300,Number(data.poll_interval_seconds)||60))*1000);
if(!open&&livePollTimer){clearInterval(livePollTimer);livePollTimer=null}
}catch(error){$("#liveBadge").textContent="SESSION STATUS UNKNOWN";$("#updatedAt").textContent=error.message}
}
async function loadLevels(){
try{
const data=await getJSON(`/api/levels?symbol=${encodeURIComponent(state.symbol)}`);
$("#levelsAsOf").textContent=`${data.data_stale?"STALE · ":""}DAILY · ${escapeHTML(data.as_of)}`;
$("#levelsMethod").textContent=`${data.method} ${data.option_levels_note}`;
$("#rankedLevels").innerHTML=data.levels.map(item=>`<div class="ranked-level"><b>${escapeHTML(item.role.toUpperCase())} · ${fmt(item.level)}</b><span>strength ${fmt(item.strength,2)} · ${fmt(item.distance_percent,2)}% from spot</span><small>${escapeHTML(item.sources.join(" · "))}${item.open_interest?` · OI ${fmtCompact(item.open_interest)} · expiry ${escapeHTML(item.expiry)}`:""}</small></div>`).join("")||'<div class="news-empty">No ranked reference levels are available.</div>';
}catch(error){$("#rankedLevels").textContent=`Support/resistance unavailable: ${error.message}`;$("#levelsAsOf").textContent="UNAVAILABLE"}
}
async function loadAlerts(){
try{
const data=await getJSON(`/api/alerts?symbol=${encodeURIComponent(state.symbol)}`);
$("#alertList").innerHTML=data.alerts?.length?data.alerts.map(item=>`<div class="anomaly-alert ${escapeHTML(item.severity)}"><b>${escapeHTML(item.severity.toUpperCase())} · ${escapeHTML(item.type.replaceAll("_"," "))}</b><br>${escapeHTML(item.message)}</div>`).join(""):`No robust return shock or 3× prior-volume spike on ${escapeHTML(data.as_of||"available history")}. ${data.data_stale?"Inputs are stale.":"Observed daily history only."}`;
}catch(error){$("#alertList").textContent=`Alerts unavailable: ${error.message}`}
}
async function loadSignal(){
try{
const data=await getJSON(`/api/signal?symbol=${encodeURIComponent(state.symbol)}`);
$("#signalSummary").innerHTML=`<strong>${escapeHTML(data.action)}</strong><small>Weighted score ${fmt(data.score,3)} · heuristic confidence ${fmt(Number(data.confidence_heuristic)*100,1)}% (not calibrated) · ${data.stale_inputs?"STALE INPUTS":"latest available daily inputs"}</small>`;
$("#signalReasons").innerHTML=(data.reasons||[]).map(reason=>`<div class="signal-reason">${escapeHTML(reason)}</div>`).join("");
$("#signalContext").innerHTML=[["NEXT CLOSE ESTIMATE",fmt(data.forecast_close)],["EXPECTED MOVE · 1σ",fmt(data.expected_move_points)],["OPTIONS CHAIN",escapeHTML(data.option_chain_status||"unavailable")],["SUPPORT / RESISTANCE",(data.price_levels?.levels||[]).slice(0,2).map(row=>fmt(row.level)).join(" · ")||"Unavailable"],["MODEL RETURN",`${data.forecast_return>=0?"+":""}${fmt(Number(data.forecast_return)*100,3)}%`],["SOURCE / RETRIEVAL",`${escapeHTML(data.source||"unknown")} · ${escapeHTML(data.retrieved_at||"unknown")}`]].map(([label,value])=>`<div><span>${label}</span><b>${value}</b></div>`).join("");
$("#signalNews").innerHTML=$("#newsList").innerHTML||"No linked headlines currently available.";
}catch(error){$("#signalSummary").textContent=`Signal unavailable: ${error.message}`;$("#signalReasons").replaceChildren();$("#signalContext").replaceChildren()}
}
function renderPaper(data){
$("#paperMetrics").innerHTML=[["STARTING VIRTUAL CAPITAL",fmt(data.starting_capital)],["EQUITY",fmt(data.equity)],["REALIZED P&L",fmt(data.realized_pnl)],["UNREALIZED P&L",fmt(data.unrealized_pnl)]].map(([label,value])=>`<div><span>${label}</span><b>${value}</b></div>`).join("");
const open=(data.open_positions||[]).map(row=>`<div class="paper-position"><b>#${row.id} ${escapeHTML(row.side.toUpperCase())} ${escapeHTML(row.symbol)}</b><span>Qty ${row.quantity} · entry ${fmt(row.entry_price)}</span><span>mark ${fmt(row.mark_price)} · P&amp;L ${fmt(row.unrealized_pnl)}</span><span>SL ${fmt(row.stop_price)} · target ${fmt(row.target_price)}</span><button type="button" data-paper-close="${row.id}">Close at daily close</button><small>${escapeHTML(row.reason)}</small></div>`).join("");
const closed=(data.closed_trades||[]).slice(0,8).map(row=>`<div class="paper-position"><b>#${row.id} ${escapeHTML(row.side.toUpperCase())} ${escapeHTML(row.symbol)} · CLOSED</b><span>entry ${fmt(row.entry_price)} · exit ${fmt(row.exit_price)}</span><span>net P&amp;L ${fmt(row.net_pnl)}</span><span>${escapeHTML(row.close_reason||"")}</span><small>${escapeHTML(row.reason)}</small></div>`).join("");
$("#paperPositions").innerHTML=`<h3>OPEN · ${open?data.open_positions.length:0}</h3>${open||'<p class="news-empty">No open virtual positions.</p>'}<h3>JOURNAL · RECENT CLOSED</h3>${closed||'<p class="news-empty">No closed paper trades.</p>'}<p class="analysis-disclaimer">${escapeHTML(data.warning)} ${escapeHTML(Object.entries(data.mark_data_status||{}).map(([symbol,status])=>`${symbol}: ${status}`).join(" · "))}</p>`;
}
async function loadPaper(){try{renderPaper(await getJSON("/api/paper/portfolio"))}catch(error){$("#paperMetrics").textContent=`Paper account unavailable: ${error.message}`}}
async function openPaperPosition(event){
event.preventDefault();const button=$("#paperForm button");button.disabled=true;
try{
const response=await fetch("/api/paper/open",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({symbol:$("#paperSymbol").value,side:$("#paperSide").value,stop_price:Number($("#paperStop").value),target_price:Number($("#paperTarget").value),risk_fraction:Number($("#paperRisk").value),reason:$("#paperReason").value})}),data=await response.json();
if(!response.ok)throw new Error(data.detail||`Request failed (${response.status})`);
$("#paperReason").value="";notify(`Paper position #${data.id} opened at ${fmt(data.entry_price)} daily close.`);await loadPaper();
}catch(error){notify(`Paper position not opened: ${error.message}`)}finally{button.disabled=false}
}
async function closePaperPosition(tradeId){
if(!window.confirm("Close this virtual position at the latest available daily close? This is not a real order."))return;
try{const response=await fetch("/api/paper/close",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({trade_id:Number(tradeId),reason:"Manual close from paper portfolio"})}),data=await response.json();if(!response.ok)throw new Error(data.detail||`Request failed (${response.status})`);notify(`Paper position closed at ${fmt(data.exit_price)}; net P&L ${fmt(data.net_pnl)}.`);await loadPaper()}catch(error){notify(`Paper close unavailable: ${error.message}`)}
}
function renderBacktest(data){
const items=[["OBSERVATIONS",data.observations],["WIN RATE",data.win_rate==null?"—":`${fmt(data.win_rate*100,1)}%`],["PROFIT FACTOR",data.profit_factor==null?"—":fmt(data.profit_factor,2)],["MAX DRAWDOWN",`${fmt(data.max_drawdown_percent,2)}%`],["ANNUALIZED SHARPE",data.sharpe_annualized==null?"—":fmt(data.sharpe_annualized,2)],["STRATEGY RETURN",`${fmt(data.strategy_total_return_percent,2)}%`],["BUY & HOLD",`${fmt(data.buy_hold_total_return_percent,2)}%`],["OUT-OF-SAMPLE",`${escapeHTML(data.out_of_sample_start)} → ${escapeHTML(data.out_of_sample_end)}`]];
$("#backtestMetrics").innerHTML=items.map(([label,value])=>`<div><span>${label}</span><b>${value}</b></div>`).join("");
const rows=data.equity_curve||[];if(!rows.length){$("#equityChart").textContent="No out-of-sample equity points.";return}
const all=rows.flatMap(row=>[row.strategy_equity,row.buy_hold_equity]),min=Math.min(...all),max=Math.max(...all),span=max-min||1,w=700,h=120,p=4,x=i=>p+i/(rows.length-1||1)*(w-2*p),y=v=>h-p-(v-min)/span*(h-2*p),line=key=>rows.map((row,i)=>`${x(i).toFixed(1)},${y(row[key]).toFixed(1)}`).join(" ");
$("#equityChart").innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Walk-forward strategy and buy-and-hold equity curves"><polyline points="${line("strategy_equity")}"/><polyline class="benchmark" points="${line("buy_hold_equity")}"/></svg><span>Strategy · solid | Buy-and-hold · dashed · costs ${fmt(Number(data.cost_rate_per_turnover)*100,3)}% per turnover</span><p>${escapeHTML(data.caveat)}</p>`;
}
async function loadBacktest(){try{renderBacktest(await getJSON(`/api/backtest?symbol=${encodeURIComponent(state.symbol)}`))}catch(error){$("#backtestMetrics").textContent=`Backtest unavailable: ${error.message}`;$("#equityChart").replaceChildren()}}
function renderCorrelationPlot(target,values,band,label){
if(!values?.length){$(target).textContent="Not enough training observations for this plot.";return}
const w=600,h=155,pad=14,mid=h/2,step=(w-pad*2)/values.length,x=i=>pad+i*step+step/2,y=v=>mid-Math.max(-1,Math.min(1,Number(v)))*58;
const bars=values.map((value,i)=>`<line class="ts-bar" x1="${x(i)}" y1="${mid}" x2="${x(i)}" y2="${y(value)}"/>`).join("");
$(target).innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label} correlation plot"><rect class="ts-band" x="${pad}" y="${y(band)}" width="${w-pad*2}" height="${y(-band)-y(band)}"/><line class="ts-zero" x1="${pad}" y1="${mid}" x2="${w-pad}" y2="${mid}"/><line class="ts-axis" x1="${pad}" y1="${h-8}" x2="${w-pad}" y2="${h-8}"/>${bars}</svg>`
}
function renderTimeSeriesLine(target,series,label,baseline=null){
const sets=series.filter(item=>item.values?.length),all=sets.flatMap(item=>item.values.map(Number)).concat((baseline||[]).map(Number)).filter(Number.isFinite);
if(!all.length){$(target).textContent="No values available for this plot.";return}
const min=Math.min(...all),max=Math.max(...all),span=max-min||Math.max(Math.abs(max)*.001,1),w=600,h=155,p=12,x=(i,length)=>p+i/Math.max(1,length-1)*(w-2*p),y=value=>h-p-(value-min)/span*(h-2*p);
const paths=sets.map(item=>`<polyline class="${item.className}" points="${item.values.map((value,i)=>`${x(i,item.values.length).toFixed(2)},${y(Number(value)).toFixed(2)}`).join(" ")}"/>`).join("");
const baselinePath=baseline?.length?`<polyline class="ts-baseline" points="${baseline.map((value,i)=>`${x(i,baseline.length).toFixed(2)},${y(Number(value)).toFixed(2)}`).join(" ")}"/>`:"";
const zeroLine=label.toLowerCase().includes("residual")&&min<=0&&max>=0?`<line class="ts-zero" x1="${p}" y1="${y(0)}" x2="${w-p}" y2="${y(0)}"/>`:"";
$(target).innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${zeroLine}${paths}${baselinePath}</svg>`
}
function stationarityCard(title,result){
if(!result||result.error)return`<div><b>${escapeHTML(title)} · UNAVAILABLE</b><small>${escapeHTML(result?.error||"Tests unavailable")}</small></div>`;
const adf=result.adf?.p_value,kpss=result.kpss?.p_value;
return`<div><b>${escapeHTML(title)}</b><span>ADF p=${pValue(adf)} · ${adf<.05?"reject unit root":"unit root not rejected"}</span><small>KPSS p=${pValue(kpss)} · ${kpss<.05?"reject stationarity":"stationarity not rejected"} · n=${result.observations}</small></div>`
}
function renderTimeSeries(data){
const info=data.symbol_data;
$("#timeSeriesStatus").textContent=`${data.name||data.symbol} (${data.symbol}) · ${info.observations} daily closes · last observation ${info.reference_date} · ${data.source||"Yahoo Finance"}${data.provider_symbol?` · Yahoo ticker ${data.provider_symbol}`:""} · ${data.data_stale?"CACHED / ARCHIVED":data.cache_status||"provider data"}${data.retrieved_at?` · fetched ${new Date(data.retrieved_at).toLocaleString("en-IN",{timeZone:"Asia/Kolkata"})} IST`:""}${data.dataset_modified_at?` · local file updated ${new Date(data.dataset_modified_at).toLocaleDateString("en-IN")}`:""}${data.provider_error?` · Yahoo unavailable: ${data.provider_error}`:""}`;
$("#timeSeriesStationarity").innerHTML=stationarityCard("LOG CLOSE · TRAIN",data.stationarity.raw_log_close)+stationarityCard("FIRST DIFFERENCE · TRAIN",data.stationarity.first_difference_log_close)+`<div><b>DIFFERENCING GUIDANCE · d=${data.stationarity.selected_d}</b><small>${escapeHTML(data.stationarity.guidance)}</small></div>`+`<div><b>SAMPLE SPLIT</b><small>${info.training_observations} train through ${escapeHTML(info.training_end)} · ${info.holdout_observations} later holdout from ${escapeHTML(info.holdout_start)}</small></div>`;
$("#timeSeriesGuidance").textContent=`ACF/PACF are calculated only on the training transformation (${data.identification.series_label.toLowerCase()}). Shaded band is an approximate 95% white-noise reference ±${fmt(data.identification.confidence_band_95,3)}, not a formal model-selection rule. Model selection uses training-only BIC within models sharing the selected differencing order; the holdout is reserved for comparison. ${data.seasonality.assumption}`;
renderCorrelationPlot("#timeSeriesAcf",data.identification.acf,data.identification.confidence_band_95,"ACF");
renderCorrelationPlot("#timeSeriesPacf",data.identification.pacf,data.identification.confidence_band_95,"PACF");
const models=data.models||[],best=models.find(model=>model.name===data.selected_model);
renderTimeSeriesLine("#timeSeriesHoldout",[
{values:data.holdout_series.actual_close,className:"ts-actual"},
...(best?.holdout_forecast_close?[{values:best.holdout_forecast_close,className:"ts-forecast"}]:[])
],"Holdout actual versus best model",data.baseline.holdout_close);
if(best?.diagnostics?.residual_tail?.length)renderTimeSeriesLine("#timeSeriesResiduals",[{values:best.diagnostics.residual_tail,className:"ts-line"}],"Selected model training residuals");
else $("#timeSeriesResiduals").textContent="Residuals unavailable because all model fits failed.";
$("#timeSeriesSplit").textContent=`Train ${escapeHTML(info.training_start)}–${escapeHTML(info.training_end)} · holdout ${escapeHTML(info.holdout_start)}–${escapeHTML(info.holdout_end)} · ${escapeHTML(data.evaluation.metric_units)}`;
const baselineMetrics=data.baseline.holdout_metrics;
const baselineRow=`<tr><td>Naive last training close · baseline</td><td>fixed at final train log-close</td><td>baseline</td><td>${fmt(baselineMetrics.mae)}</td><td>${fmt(baselineMetrics.rmse)}</td><td>—</td><td>—</td><td>—</td></tr>`;
$("#timeSeriesModels").innerHTML=baselineRow+models.map(model=>{
const m=model.holdout_metrics,d=model.diagnostics,order=model.seasonal_order?`${model.order.join(",")} × (${model.seasonal_order.join(",")})`:`(${model.order.join(",")})`;
return`<tr><td>${escapeHTML(model.name)}${model.name===data.selected_model?" · selected":""}</td><td>${escapeHTML(order)}</td><td>${escapeHTML(model.status)}${model.error?` · ${escapeHTML(model.error)}`:""}</td><td>${m?fmt(m.mae):"—"}</td><td>${m?fmt(m.rmse):"—"}</td><td>${model.aic==null?"—":fmt(model.aic,1)}</td><td>${model.bic==null?"—":fmt(model.bic,1)}</td><td>${pValue(d?.ljung_box_p_value)}</td></tr>`
}).join("");
$("#timeSeriesDetails").innerHTML=`<div class="ts-model-details">${models.map(model=>{
const d=model.diagnostics,params=Object.entries(model.parameters||{}).map(([name,value])=>`<span>${escapeHTML(name)}=${value==null?"—":fmt(value,4)}</span>`).join("");
return`<article class="ts-model-card ${model.name===data.selected_model?"ts-selected":""}"><h4>${escapeHTML(model.name)} · ${escapeHTML(model.status)}</h4>${model.error?`<p>${escapeHTML(model.error)}</p>`:`<div class="ts-params">${params||"<span>No finite parameter estimates</span>"}</div><p>Ljung–Box lag ${d.ljung_box_lag} · Q=${d.ljung_box_statistic==null?"—":fmt(d.ljung_box_statistic,2)} · p=${pValue(d.ljung_box_p_value)} · residual n=${d.residual_observations} · ${d.converged?"optimizer converged":"optimizer convergence not confirmed"}</p>${d.warnings?.length?`<p>Fit warning: ${escapeHTML(d.warnings.join(" · "))}</p>`:""}`}</article>`
}).join("")}</div>`;
const forecast=data.next_session_forecast;
$("#timeSeriesForecast").innerHTML=forecast.predicted_close==null?`<b>Next-session estimate unavailable.</b> ${escapeHTML(forecast.refit_status)} · ${escapeHTML(data.diagnostic_caveat)}`:`<b>Next-session model estimate · ${escapeHTML(forecast.target_date)}</b><br><strong>${fmt(forecast.predicted_close)}</strong> · ${escapeHTML(forecast.model)} · ${escapeHTML(forecast.refit_status)}<br>${escapeHTML(forecast.caveat)} ${escapeHTML(data.diagnostic_caveat)}`;
}
async function loadTimeSeries(refresh=false){
$("#timeSeriesStatus").textContent="Loading cached daily data and fitting the classical candidate set…";
$("#runTimeSeries").disabled=true;
$("#timeSeriesModels").innerHTML='<tr><td colspan="8">Loading model fits…</td></tr>';
$("#timeSeriesStationarity").textContent="Running stationarity tests…";$("#timeSeriesGuidance").textContent="";
$("#timeSeriesAcf").textContent="Calculating ACF…";$("#timeSeriesPacf").textContent="Calculating PACF…";
$("#timeSeriesHoldout").textContent="Fitting holdout forecasts…";$("#timeSeriesResiduals").textContent="Fitting residual diagnostics…";
$("#timeSeriesSplit").textContent="Preparing chronological split…";$("#timeSeriesDetails").replaceChildren();
$("#timeSeriesForecast").textContent="Selecting a converged model using training-only information criteria…";
try{const period=$("#timeSeriesPeriod").value,symbol=$("#timeSeriesSymbol").value;renderTimeSeries(await getJSON(`/api/time-series?symbol=${encodeURIComponent(symbol)}&period=${encodeURIComponent(period)}&refresh=${refresh}`))}
catch(error){$("#timeSeriesStatus").textContent=`Analysis unavailable: ${error.message}`;$("#timeSeriesModels").innerHTML='<tr><td colspan="8">No model results; check sample size or provider status.</td></tr>';$("#timeSeriesStationarity").textContent=error.message;$("#timeSeriesGuidance").textContent="No ACF/PACF output without valid input data.";$("#timeSeriesAcf").textContent="Unavailable";$("#timeSeriesPacf").textContent="Unavailable";$("#timeSeriesHoldout").textContent="No holdout forecast is available.";$("#timeSeriesResiduals").textContent="No fitted-model residuals are available.";$("#timeSeriesSplit").textContent="No chronological split was created.";$("#timeSeriesForecast").textContent="No forecast is shown when analysis fails."}
finally{$("#runTimeSeries").disabled=false}
}
document.querySelectorAll("[data-dashboard-tab]").forEach(button=>button.addEventListener("click",()=>activateDashboardTab(button.dataset.dashboardTab)));
document.querySelectorAll(".nav-link").forEach(link=>link.addEventListener("click",event=>{const target=link.getAttribute("href");if(target==="#forecast"){event.preventDefault();activateDashboardTab("models")}else if(target==="#intelligence"){event.preventDefault();activateDashboardTab("levels")}else if(target==="#options"){event.preventDefault();activateDashboardTab("chain")}else if(target==="#overview"||target==="#scenarios"||target==="#headlines"){event.preventDefault();activateDashboardTab("live")}}));
$("#refreshSignal").addEventListener("click",loadSignal);$("#runBacktest").addEventListener("click",loadBacktest);$("#refreshOptions").addEventListener("click",()=>loadOptions(true));
$("#runTimeSeries").addEventListener("click",()=>loadTimeSeries(true));
$("#timeSeriesSymbol").addEventListener("change",loadTimeSeries);
$("#timeSeriesPeriod").addEventListener("change",loadTimeSeries);
$("#paperForm").addEventListener("submit",openPaperPosition);
$("#paperPositions").addEventListener("click",event=>{const button=event.target.closest("[data-paper-close]");if(button)closePaperPosition(button.dataset.paperClose)});
$("#replayOptions").addEventListener("click",async()=>{
const symbol=state.optionsSymbol||state.symbol,filename=$("#optionSnapshot").value;if(!filename)return;
try{const query=new URLSearchParams({symbol,replay:"true",snapshot:filename}),chain=await getJSON(`/api/options?${query}`);renderOptionChain(chain)}catch(error){notify(`Snapshot replay unavailable: ${error.message}`)}
});
$("#analyzeStrikes").addEventListener("click",analyzeStrikeCandidates);
document.querySelectorAll(".watch-card").forEach(button=>button.addEventListener("click",()=>{loadLive();if(document.querySelector('[data-dashboard-panel="levels"].dashboard-panel-active'))loadLevels();if(document.querySelector('[data-dashboard-panel="signal"].dashboard-panel-active'))loadSignal();if(document.querySelector('[data-dashboard-panel="paper"].dashboard-panel-active'))loadPaper();if(document.querySelector('[data-dashboard-panel="live"].dashboard-panel-active'))loadAlerts();if(document.querySelector('[data-dashboard-panel="models"].dashboard-panel-active')){loadForecast(false);loadBacktest()}if(document.querySelector('[data-dashboard-panel="arima"].dashboard-panel-active'))loadTimeSeries()}));
syncLivePolling();marketStatusTimer=setInterval(syncLivePolling,300000);
if(window.location.pathname==="/arima"&&["^NSEI","^NSEBANK"].includes(state.symbol))$("#timeSeriesSymbol").value=state.symbol;
activateDashboardTab(window.location.pathname==="/arima"?"arima":"live");
