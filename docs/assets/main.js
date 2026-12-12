const figures = [
  ['01_01_signals_overview.png','Signal inventory','data','IODA connectivity signals across all four study windows.'],
  ['02_02_ping_by_province.png','Provincial ping signal','data','Hourly ping-responsive /24 blocks by province and event window.'],
  ['03_03_counterfactual_national_E1_E2.png','National counterfactuals','counterfactual','Observed signals against Bayesian no-shutdown forecasts for E1 and E2.'],
  ['04_04_counterfactual_provinces_E1.png','E1 provincial counterfactuals','counterfactual','May 2023 event estimates across the study provinces.'],
  ['05_05_counterfactual_provinces_E2.png','E2 provincial counterfactuals','counterfactual','Election-day estimates across the study provinces.'],
  ['06_06_counterfactual_E3_E4.png','E3 and E4 counterfactuals','counterfactual','Later event windows and their uncertainty bands.'],
  ['07_07_impact_forest.png','Impact forest plot','results','Posterior percentage changes and 94% HDIs for analysed series.'],
  ['08_08_recovery_posteriors.png','Recovery posteriors','results','Estimated recovery-time distributions after the reported event end.'],
  ['09_09_its_ppc.png','Posterior predictive check','diagnostics','ITS fit and posterior predictive check for a representative series.'],
  ['10_10_its_trace.png','ITS sampler trace','diagnostics','NUTS sampling trace used to inspect mixing and convergence.'],
  ['11_11_its_prior_predictive.png','Prior predictive check','diagnostics','Prior behaviour before seeing observations.'],
  ['12_12_hier_trace.png','Hierarchical model trace','diagnostics','Trace diagnostics for the partially pooled province-event model.'],
  ['13_13_hier_province_event_effects.png','Hierarchical effects','results','Province and event effects after partial pooling.'],
  ['14_14_hmm_state_probabilities.png','Unsupervised HMM detection','hmm','Posterior disruption probability without feeding shutdown labels to the model.'],
  ['15_15_hmm_trace.png','HMM sampler trace','diagnostics','Trace diagnostics for the two-state hidden Markov model.'],
  ['16_16_bnn_vs_its_holdout.png','BNN and ITS hold-out','comparison','Held-out coverage and error comparison for the two counterfactual models.'],
  ['17_17_bnn_vs_its_scores.png','Model scores','comparison','Predictive-score comparison between Bayesian neural network and seasonal ITS.'],
  ['18_18_bnn_vs_its_impact.png','Impact robustness','comparison','ITS and BNN impact estimates compared across analysed series.'],
  ['19_19_E4_alternative_signals.png','E4 alternative signals','data','Additional Balochistan signals examined for the 2025 event.'],
  ['20_research_questions_and_models.png','Research questions and models','workflow','Four complementary Bayesian analyses used in the study.'],
  ['21_saved_sampling_diagnostics.png','Saved sampling diagnostics','diagnostics','Committed diagnostics loaded from saved analysis summaries.'],
  ['22_verified_national_impacts.png','Verified national impacts','results','Saved national impact summaries for the first two events.'],
  ['23_robustness_and_model_comparison.png','Robustness and model comparison','comparison','Saved ITS and BNN agreement plus AR(1) evidence.'],
  ['24_reproducible_workflow.png','Reproducible workflow','workflow','How public data becomes figures, results, and report evidence.']
];

const gallery = document.querySelector('#gallery');
const filters = document.querySelector('#filters');
const search = document.querySelector('#figure-search');
const dialog = document.querySelector('.lightbox');
const dialogImage = dialog.querySelector('img');
const dialogCaption = dialog.querySelector('figcaption');
const categoryNames = ['all', ...new Set(figures.map(([, , category]) => category))];
let activeCategory = 'all'; let visible = figures; let current = 0; let touchX = null;

function renderFilters(){filters.innerHTML=categoryNames.map(category=>`<button class="${category===activeCategory?'active':''}" data-category="${category}">${category==='all'?'All figures':category}</button>`).join('');}
function renderGallery(){const term=search.value.trim().toLowerCase(); visible=figures.filter((figure)=> (activeCategory==='all'||figure[2]===activeCategory) && figure.slice(1).join(' ').toLowerCase().includes(term)); gallery.innerHTML=visible.map((figure,index)=>`<article class="figure-card" tabindex="0" role="button" data-index="${index}" aria-label="Zoom ${figure[1]}"><span class="zoom-badge" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5M11 8.5v5M8.5 11h5"/></svg></span><img src="assets/figures/cards/${figure[0]}" alt="${figure[1]}" decoding="async"><div><b>${figure[1]}</b><p>${figure[3]}</p></div></article>`).join(''); if(!visible.length)gallery.innerHTML='<p>No figures match this search.';
}
function openFigure(index){current=(index+visible.length)%visible.length;const item=visible[current];dialogImage.src=`assets/figures/full/${item[0]}`;dialogImage.alt=item[1];dialogCaption.textContent=`${item[1]} — ${item[3]}`;if(!dialog.open)dialog.showModal();}
function next(delta){if(visible.length)openFigure(current+delta)}
renderFilters();renderGallery();
filters.addEventListener('click',(event)=>{const button=event.target.closest('button');if(!button)return;activeCategory=button.dataset.category;renderFilters();renderGallery();});
search.addEventListener('input',renderGallery);
gallery.addEventListener('click',(event)=>{const card=event.target.closest('.figure-card');if(card)openFigure(Number(card.dataset.index));});
gallery.addEventListener('keydown',(event)=>{if((event.key==='Enter'||event.key===' ')&&event.target.classList.contains('figure-card')){event.preventDefault();openFigure(Number(event.target.dataset.index));}});
dialog.querySelector('.lightbox-close').addEventListener('click',()=>dialog.close());dialog.querySelector('.lightbox-prev').addEventListener('click',()=>next(-1));dialog.querySelector('.lightbox-next').addEventListener('click',()=>next(1));
dialog.addEventListener('click',(event)=>{if(event.target===dialog)dialog.close();});dialog.addEventListener('touchstart',(event)=>touchX=event.changedTouches[0].clientX,{passive:true});dialog.addEventListener('touchend',(event)=>{if(touchX===null)return;const delta=event.changedTouches[0].clientX-touchX;if(Math.abs(delta)>45)next(delta>0?-1:1);touchX=null;},{passive:true});
document.addEventListener('keydown',(event)=>{if(!dialog.open)return;if(event.key==='Escape')dialog.close();if(event.key==='ArrowLeft')next(-1);if(event.key==='ArrowRight')next(1);});

const themeButton=document.querySelector('.theme-toggle');const savedTheme=localStorage.getItem('shutdown-theme');if(savedTheme==='dark')document.documentElement.dataset.theme='dark';function syncTheme(){const dark=document.documentElement.dataset.theme==='dark';themeButton.textContent=dark?'☀':'☾';themeButton.setAttribute('aria-label',dark?'Switch to light theme':'Switch to dark theme');}syncTheme();themeButton.addEventListener('click',()=>{document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark';localStorage.setItem('shutdown-theme',document.documentElement.dataset.theme);syncTheme();});
const menu = document.querySelector('.menu-toggle');
const nav = document.querySelector('#primary-navigation');
const navScrollbar = document.querySelector('.nav-scrollbar');
const compactNav = window.matchMedia('(max-width: 1240px)');
const touchNav = window.matchMedia('(max-width: 1240px) and (pointer: coarse)');

function syncNavScrollbar() {
  const scrollRange = nav.scrollHeight - nav.clientHeight;
  const trackHeight = nav.clientHeight - 12;
  navScrollbar.hidden = !touchNav.matches || scrollRange <= 0 || trackHeight <= 0;
  if (navScrollbar.hidden) return;

  const thumbHeight = Math.max(12, trackHeight * nav.clientHeight / nav.scrollHeight);
  const progress = Math.min(1, Math.max(0, nav.scrollTop / scrollRange));
  navScrollbar.style.setProperty('--scroll-track-height', `${trackHeight}px`);
  navScrollbar.style.setProperty('--scroll-thumb-height', `${thumbHeight}px`);
  navScrollbar.style.setProperty('--scroll-thumb-offset', `${progress * (trackHeight - thumbHeight)}px`);
}

function setMenuOpen(open) {
  nav.classList.toggle('open', open);
  menu.setAttribute('aria-expanded', String(open));
  menu.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  syncNavScrollbar();
}

menu.addEventListener('click', () => setMenuOpen(!nav.classList.contains('open')));
nav.addEventListener('scroll', syncNavScrollbar, { passive: true });
window.addEventListener('resize', syncNavScrollbar);
touchNav.addEventListener('change', syncNavScrollbar);
nav.addEventListener('click', (event) => {
  if (event.target.closest('a')) setMenuOpen(false);
});
document.addEventListener('click', (event) => {
  if (nav.classList.contains('open') && !nav.contains(event.target) && !menu.contains(event.target)) {
    setMenuOpen(false);
  }
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && nav.classList.contains('open')) {
    setMenuOpen(false);
    menu.focus();
  }
});
compactNav.addEventListener('change', () => setMenuOpen(false));
const backTop=document.querySelector('.back-top');window.addEventListener('scroll',()=>backTop.classList.toggle('visible',window.scrollY>650),{passive:true});backTop.addEventListener('click',()=>window.scrollTo({top:0,behavior:'smooth'}));
const sections=[...document.querySelectorAll('main section[id]')],links=[...document.querySelectorAll('.nav-links a')];
/* pick the section that crosses a line one third down the screen. A scroll
   based check works in both directions and at the page bottom, where an
   intersection observer can miss a short section such as the limits list. */
function syncActiveLink(){
  const line=window.scrollY+window.innerHeight*0.34;
  let current = sections[0];
  sections.forEach((section)=>{ if(section.getBoundingClientRect().top+window.scrollY<=line) current=section; });
  if(window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-2) current=sections[sections.length-1];
  const target = `#${current.dataset.navGroup || current.id}`;
  links.forEach((link)=>link.classList.toggle('active',link.getAttribute('href')===target));
}
window.addEventListener('scroll',syncActiveLink,{passive:true});
window.addEventListener('resize',syncActiveLink);
window.addEventListener('hashchange',syncActiveLink);
syncActiveLink();
document.querySelectorAll('.copy-button').forEach(button=>button.addEventListener('click',async()=>{await navigator.clipboard.writeText(button.dataset.copy);const old=button.textContent;button.textContent='Copied';setTimeout(()=>button.textContent=old,1200);}));
