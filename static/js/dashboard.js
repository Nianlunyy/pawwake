/**
 * Pawwake - Dashboard JavaScript
 * 整合记忆管理、导入、导出功能
 * 支持三层记忆架构 v2
 */

// ============================================
// 内联 SVG 图标（Lucide 风格，24x24 viewBox）
// ============================================
const ICONS = (() => {
    const s = (inner, size = 16) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${inner}</svg>`;
    return {
        trash:      (sz) => s('<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>', sz),
        paperclip:  (sz) => s('<path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"/>', sz),
        gitMerge:   (sz) => s('<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 0 0 9 9"/>', sz),
    };
})();

// ============================================
// 全局状态
// ============================================
let allMemories = [];
let pendingJsonData = null;
let currentLayer = 'all';
let currentMemoryStatus = 'active';
let memoryLayerStats = null;
let memCurrentPage = 1;
let manageMsgTimer = null;
let mergeMemoryIds = [];
let organizeDrafts = [];
let currentOrganizeDraftIndex = null;
let organizePollTimer = null;
let organizeConfirming = false;
const MEM_PER_PAGE = 50;

const LAYER_NAMES = {
    1: '碎片',
    2: '事件',
    3: '核心'
};

// ============================================
// 初始化
// ============================================
document.addEventListener('DOMContentLoaded', () => {
    // 初始化侧边栏导航
    initNavigation();
    // 初始化Tab切换
    initTabs();
    // 加载记忆数据（单次加载并同步更新管理页与导出页统计，避免首屏重复拉取）
    loadMemories();
    pollBackfillStatus();
});

// ============================================
// 侧边栏导航
// ============================================
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item[data-section]');
    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const section = item.dataset.section;
            switchSection(section);
        });
    });
}

function switchSection(name) {
    // 更新导航激活状态
    document.querySelectorAll('.nav-item[data-section]').forEach(item => {
        item.classList.toggle('active', item.dataset.section === name);
    });
    
    // 切换内容区域
    document.querySelectorAll('.section').forEach(section => {
        section.classList.toggle('active', section.id === 'section-' + name);
    });
    
    // 切换到导出页面时刷新统计
    if (name === 'export') {
        loadExportStats();
    }
    if (name === 'manage') {
        pollBackfillStatus();
    }
    if (name === 'conversations') {
        loadConversationList(1);
        pollConversationBackfillStatus();
    }
    if (name === 'threads') {
        loadThreads();
    }
    if (name === 'settings') {
        loadSettings();
    }
}

// ============================================
// Tab 切换（导入页面）
// ============================================
function initTabs() {
    const tabs = document.querySelectorAll('.tab[data-tab]');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const tabName = tab.dataset.tab;
            
            // 更新Tab激活状态
            document.querySelectorAll('.tab[data-tab]').forEach(t => {
                t.classList.toggle('active', t.dataset.tab === tabName);
            });
            
            // 切换Tab面板
            document.querySelectorAll('.tab-panel').forEach(panel => {
                panel.classList.toggle('active', panel.id === 'tab-' + tabName);
            });
            
            // 清除消息
            clearImportResult();
        });
    });
}

// ============================================
// 分层 Tab 切换
// ============================================
function switchMemoryStatus(status) {
    currentMemoryStatus = status;
    memCurrentPage = 1;
    clearSelection();
    document.querySelectorAll('.status-tab').forEach(tab => {
        tab.classList.toggle('active', tab.dataset.status === status);
    });
    document.getElementById('consolidateBtn').style.display = status === 'active' ? '' : 'none';
    const revertAllBtn = document.getElementById('revertAllMergesBtn');
    if (revertAllBtn) revertAllBtn.style.display = status === 'active' ? '' : 'none';
    document.getElementById('semanticSearchBtn').style.display = status === 'active' ? '' : 'none';
    document.getElementById('coreCandidatesBtn').style.display = status === 'active' ? '' : 'none';
    document.getElementById('cleanupArchivedCard').style.display = status === 'archived' ? '' : 'none';
    updateLayerCounts(memoryLayerStats);
    filterAndSort();
}

function switchLayer(layer) {
    currentLayer = layer;
    memCurrentPage = 1;
    clearSelection();
    document.querySelectorAll('.layer-tab[data-layer]').forEach(tab => {
        tab.classList.toggle('active', tab.dataset.layer == layer);
    });
    filterAndSort();
}

function updateLayerCounts(stats) {
    if (!stats) return;
    memoryLayerStats = stats;
    const el1 = document.getElementById('count-layer-1');
    const el2 = document.getElementById('count-layer-2');
    const el3 = document.getElementById('count-layer-3');
    const countFor = layer => {
        const layerStats = stats['layer_' + layer] || {};
        if (currentMemoryStatus === 'archived') {
            return (layerStats.total || 0) - (layerStats.active || 0);
        }
        return layerStats.active || 0;
    };
    if (el1) el1.textContent = countFor(1);
    if (el2) el2.textContent = countFor(2);
    if (el3) el3.textContent = countFor(3);
}

// ============================================
// 记忆管理功能
// ============================================
async function loadMemories() {
    try {
        const resp = await fetch('/api/memories');
        const data = await resp.json();
        allMemories = data.memories || [];
        if (data.layer_stats) updateLayerCounts(data.layer_stats);
        document.getElementById('stats').textContent = '共 ' + allMemories.length + ' 条记忆';
        const exportEl = document.getElementById('export-stats');
        if (exportEl) exportEl.textContent = '当前共有 ' + allMemories.length + ' 条记忆';
        filterAndSort();
    } catch(e) {
        showManageMsg('error', '加载失败：' + e.message);
    }
}

function renderTable(mems, startIndex) {
    startIndex = startIndex || 0;
    const tbody = document.getElementById('tbody');
    const successorIds = new Set(allMemories
        .filter(m => m.superseded_by != null)
        .map(m => m.superseded_by));
    tbody.innerHTML = mems.map((m, i) => {
        const layer = m.layer || 1;
        const isInactive = m.is_active === false;
        const rowClass = isInactive ? 'inactive-row' : '';
        const titleDisplay = m.title || '';
        const mergedFrom = m.merged_from || [];
        const candidateInfo = m.candidate_reasons && m.candidate_reasons.length
            ? '<small class="form-hint">候选：' + escapeHtml(m.candidate_reasons.join('；')) + '</small>'
            : '';
        
        // 层级下拉选择器
        const layerSelect = '<select class="layer-select" id="l_' + m.id + '" onchange="changeLayer(' + m.id + ')">' +
            '<option value="1"' + (layer === 1 ? ' selected' : '') + '>碎片</option>' +
            '<option value="2"' + (layer === 2 ? ' selected' : '') + '>事件</option>' +
            '<option value="3"' + (layer === 3 ? ' selected' : '') + '>核心</option>' +
            '</select>';
        
        // 合并来源提示
        let mergeInfo = '';
        if (mergedFrom.length > 0) {
            mergeInfo = '<div class="merge-info" onclick="showMergeSource(' + m.id + ')">' +
                ICONS.paperclip(12) + ' 由 ' + mergedFrom.length + ' 条合并</div>';
        }

        let versionInfo = '';
        if (m.superseded_by != null) {
            versionInfo = '<div class="merge-info" onclick="showVersionChain(' + m.id + ')">' +
                ICONS.paperclip(12) + ' 已被新版本取代</div>';
        } else if (successorIds.has(m.id)) {
            versionInfo = '<div class="merge-info" onclick="showVersionChain(' + m.id + ')">' +
                ICONS.paperclip(12) + ' 查看旧版本</div>';
        }
        
        // 撤回按钮（只有事件记忆且有合并来源时显示）
        let revertBtn = '';
        if (layer === 2 && mergedFrom.length > 0) {
            revertBtn = '<button class="btn btn-warning btn-sm" onclick="revertMerge(' + m.id + ')">撤回</button>';
        }
        const promoteBtn = candidateInfo
            ? '<button class="btn btn-success btn-sm" onclick="promoteCandidate(' + m.id + ')">升级核心</button>'
            : '';
        const pinBtn = m.is_pinned
            ? '<button class="btn btn-secondary btn-sm" onclick="togglePinned(' + m.id + ', false)">取消常驻</button>'
            : (!isInactive
                ? '<button class="btn btn-warning btn-sm" onclick="togglePinned(' + m.id + ', true)">设为常驻</button>'
                : '');
        
        // 恢复按钮（只有已归档的记忆显示）
        let restoreBtn = '';
        let deleteBtn = '<button class="btn btn-danger btn-sm" onclick="delMem(' + m.id + ')">删除</button>';
        if (isInactive) {
            if (m.superseded_by != null) {
                restoreBtn = '<button class="btn btn-warning btn-sm" onclick="undoSupersede(' + m.id + ')">撤销取代</button>';
                deleteBtn = '';
            } else {
                restoreBtn = '<button class="btn btn-success btn-sm" onclick="restoreMem(' + m.id + ')">恢复</button>';
                deleteBtn = '<button class="btn btn-danger btn-sm" onclick="delMem(' + m.id + ', true)">永久删除</button>';
            }
        }
        
        return '<tr data-id="' + m.id + '" class="' + rowClass + '">' +
            '<td class="col-check"><input type="checkbox" class="mem-check" value="' + m.id + '" onchange="updateFloatingBar()"' +
                (m.is_pinned ? ' disabled title="先取消常驻再做批量操作"' : '') + '></td>' +
            '<td class="col-id">' + (startIndex + i + 1) + mergeInfo + versionInfo + '</td>' +
            '<td class="col-layer">' + layerSelect + '</td>' +
            '<td class="col-title"><input type="text" class="title-input" id="t_' + m.id + '" value="' + escapeHtml(titleDisplay) + '" placeholder="无标题">' + candidateInfo + '</td>' +
            '<td class="col-content"><textarea class="content-textarea" id="c_' + m.id + '">' + escapeHtml(m.content) + '</textarea></td>' +
            '<td class="col-importance"><input type="number" class="importance-input" id="i_' + m.id + '" value="' + m.importance + '" min="1" max="10"></td>' +
            '<td class="col-time">' + fmtTime(m.event_date || m.created_at) +
                (m.is_pinned ? '<div class="reminder-tag" title="每轮优先注入">📌 常驻</div>' : '') +
                (m.remind_at ? '<div class="reminder-tag" title="到期后自动注入一次">⏰ ' + escapeHtml(m.remind_at.slice(0, 16)) + (m.reminder_delivered_at ? '（已提醒）' : '') + '</div>' : '') +
            '</td>' +
            '<td class="col-actions"><div class="row-actions">' +
                '<button class="btn btn-primary btn-sm" onclick="saveMem(' + m.id + ')">保存</button>' +
                pinBtn +
                promoteBtn +
                revertBtn +
                restoreBtn +
                deleteBtn +
            '</div></td>' +
            '</tr>';
    }).join('');
}

function escapeHtml(s) {
    if (!s) return '';
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function fmtTime(s) { return s || '-'; }

function filterAndSort() {
    const q = document.getElementById('searchBox').value.trim().toLowerCase();
    const sort = document.getElementById('sortSelect').value;
    const dateVal = document.getElementById('dateFilter').value;

    let mems = allMemories.filter(m => currentMemoryStatus === 'archived'
        ? m.is_active === false
        : m.is_active !== false);
    if (currentLayer !== 'all') mems = mems.filter(m => (m.layer || 1) == currentLayer);
    if (q) mems = mems.filter(m => m.content.toLowerCase().includes(q) || (m.title && m.title.toLowerCase().includes(q)));
    if (dateVal) mems = mems.filter(m => {
        const d = m.event_date || (m.created_at && fmtTime(m.created_at).slice(0, 10));
        return d && String(d).slice(0, 10) === dateVal;
    });
    
    mems = [...mems].sort((a, b) => {
        if (sort === 'id-desc') return b.id - a.id;
        if (sort === 'id-asc') return a.id - b.id;
        if (sort === 'imp-desc') return b.importance - a.importance || b.id - a.id;
        if (sort === 'imp-asc') return a.importance - b.importance || a.id - b.id;
        return 0;
    });
    
    // 分页
    const totalItems = mems.length;
    const totalPages = Math.max(1, Math.ceil(totalItems / MEM_PER_PAGE));
    if (memCurrentPage > totalPages) memCurrentPage = totalPages;
    const start = (memCurrentPage - 1) * MEM_PER_PAGE;
    const pageMems = mems.slice(start, start + MEM_PER_PAGE);
    
    renderTable(pageMems, start);
    renderMemPagination(totalItems, totalPages);
    
    const parts = [];
    if (q || dateVal || currentLayer !== 'all') {
        parts.push('筛选到 ' + totalItems + ' 条');
        if (currentLayer !== 'all') parts.push('层级: ' + LAYER_NAMES[currentLayer]);
        if (dateVal) parts.push('日期: ' + dateVal);
    } else {
        const statusLabel = currentMemoryStatus === 'archived' ? '已归档记忆' : '活跃记忆';
        parts.push('共 ' + totalItems + ' 条' + statusLabel);
    }
    if (totalPages > 1) {
        parts.push(`第 ${memCurrentPage}/${totalPages} 页`);
    }
    document.getElementById('stats').textContent = parts.join('  ');
}

function renderMemPagination(totalItems, totalPages) {
    // 在表格后面渲染分页控件
    let paginationEl = document.getElementById('mem-pagination');
    if (!paginationEl) {
        const tableCard = document.querySelector('.table-card');
        if (tableCard) {
            paginationEl = document.createElement('div');
            paginationEl.id = 'mem-pagination';
            paginationEl.style.cssText = 'display: flex; justify-content: center; align-items: center; gap: 8px; padding: 16px 0;';
            tableCard.appendChild(paginationEl);
        } else {
            return;
        }
    }
    
    if (totalPages <= 1) {
        paginationEl.innerHTML = '';
        return;
    }
    
    let html = '';
    html += `<button class="btn btn-sm" onclick="goMemPage(1)" ${memCurrentPage === 1 ? 'disabled' : ''}>«</button>`;
    html += `<button class="btn btn-sm" onclick="goMemPage(${memCurrentPage - 1})" ${memCurrentPage === 1 ? 'disabled' : ''}>‹</button>`;
    
    // 显示页码（最多显示5个）
    let startPage = Math.max(1, memCurrentPage - 2);
    let endPage = Math.min(totalPages, startPage + 4);
    startPage = Math.max(1, endPage - 4);
    
    for (let p = startPage; p <= endPage; p++) {
        html += `<button class="btn btn-sm${p === memCurrentPage ? ' btn-primary' : ''}" onclick="goMemPage(${p})">${p}</button>`;
    }
    
    html += `<button class="btn btn-sm" onclick="goMemPage(${memCurrentPage + 1})" ${memCurrentPage === totalPages ? 'disabled' : ''}>›</button>`;
    html += `<button class="btn btn-sm" onclick="goMemPage(${totalPages})" ${memCurrentPage === totalPages ? 'disabled' : ''}>»</button>`;
    html += `<span style="color: var(--text-muted); font-size: 13px; margin-left: 8px;">${totalItems} 条</span>`;
    
    paginationEl.innerHTML = html;
}

function goMemPage(page) {
    memCurrentPage = page;
    filterAndSort();
    // 滚到表格顶部
    document.querySelector('.table-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function clearDateFilter() {
    document.getElementById('dateFilter').value = '';
    filterAndSort();
}

async function semanticSearch() {
    if (currentMemoryStatus !== 'active') {
        showManageMsg('warning', '语义搜索只查询活跃记忆');
        return;
    }
    const q = document.getElementById('searchBox').value.trim();
    if (!q) { alert('请先在搜索框输入关键词'); return; }
    
    document.getElementById('stats').textContent = '语义搜索中...';
    
    try {
        const resp = await fetch('/api/memories/search?q=' + encodeURIComponent(q) + '&limit=20');
        const data = await resp.json();
        
        if (data.error) {
            document.getElementById('stats').textContent = '❌ ' + data.error;
            return;
        }
        
        const results = data.results || [];
        renderTable(results);
        if (data.warning) {
            showManageMsg('warning', '⚠️ ' + data.warning);
        }
        
        // 隐藏分页（语义搜索结果不分页）
        const paginationEl = document.getElementById('mem-pagination');
        if (paginationEl) paginationEl.innerHTML = '';
        
        const scoreInfo = results.length > 0
            ? results.map((r, i) => `第${i + 1}条(${(r.score || 0).toFixed(3)})`).join(', ')
            : '';
        
        const modeLabel = data.mode === 'hybrid' ? '语义搜索' : '关键词搜索';
        const stats = document.getElementById('stats');
        stats.textContent = `🔍 ${modeLabel} "${q}" → ${results.length} 条结果` +
            (scoreInfo ? ` [${scoreInfo}]` : '') + '\u00a0\u00a0';
        const backLink = document.createElement('a');
        backLink.href = '#';
        backLink.textContent = '← 返回全部';
        backLink.style.color = 'var(--primary)';
        backLink.addEventListener('click', (event) => {
            event.preventDefault();
            exitSemanticSearch();
        });
        stats.appendChild(backLink);
    } catch(e) {
        document.getElementById('stats').textContent = '❌ 搜索失败: ' + e.message;
    }
}

function exitSemanticSearch() {
    document.getElementById('searchBox').value = '';
    memCurrentPage = 1;
    filterAndSort();
}

async function changeLayer(id) {
    const layerEl = document.getElementById('l_' + id);
    const newLayer = parseInt(layerEl.value);
    
    try {
        const resp = await fetch('/api/memories/' + id, {
            method: 'PUT',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({layer: newLayer})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
            loadMemories();
        } else {
            showManageMsg('success', '✅ 层级已改为 ' + LAYER_NAMES[newLayer]);
            const mem = allMemories.find(m => m.id === id);
            if (mem) mem.layer = newLayer;
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function saveMem(id) {
    const content = document.getElementById('c_' + id).value;
    const importance = parseInt(document.getElementById('i_' + id).value);
    const titleEl = document.getElementById('t_' + id);
    const layerEl = document.getElementById('l_' + id);
    const title = titleEl ? titleEl.value : null;
    const layer = layerEl ? parseInt(layerEl.value) : null;
    
    try {
        const resp = await fetch('/api/memories/' + id, {
            method: 'PUT',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({content, importance, title, layer})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已保存这条记忆');
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function delMem(id, hard = false) {
    const confirmMsg = hard
        ? '确定永久删除这条已归档记忆？此操作不可恢复！'
        : '确定删除这条活跃记忆？（删除后可恢复）';
    if (!confirm(confirmMsg)) return;
    try {
        const soft = !hard;
        const resp = await fetch('/api/memories/' + id + '?soft=' + soft, { method: 'DELETE' });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const action = hard ? '已永久删除这条记忆' : '已删除这条记忆';
            const recovery = hard ? '' : '（可恢复）';
            showManageMsg('success', '✅ ' + action + recovery);
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function restoreMem(id) {
    try {
        const resp = await fetch('/api/memories/' + id + '/restore', { method: 'POST' });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已恢复这条记忆');
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function togglePinned(id, isPinned) {
    try {
        const resp = await fetch('/api/memories/' + id, {
            method: 'PUT',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({is_pinned: isPinned})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', isPinned ? '✅ 已设为常驻记忆' : '✅ 已取消常驻');
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function batchSave() {
    const checked = [...document.querySelectorAll('.mem-check:checked')].map(c => parseInt(c.value));
    if (checked.length === 0) { showManageMsg('error', '请先勾选要保存的记忆'); return; }
    
    const updates = [];
    checked.forEach(id => {
        const cEl = document.getElementById('c_' + id);
        const iEl = document.getElementById('i_' + id);
        const tEl = document.getElementById('t_' + id);
        const lEl = document.getElementById('l_' + id);
        if (cEl && iEl) {
            updates.push({
                id,
                content: cEl.value,
                importance: parseInt(iEl.value),
                title: tEl ? tEl.value : null,
                layer: lEl ? parseInt(lEl.value) : null
            });
        }
    });
    
    if (!confirm('确定保存选中的 ' + updates.length + ' 条记忆的修改？')) return;
    try {
        const resp = await fetch('/api/memories/batch-update', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({updates: updates})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已保存 ' + data.updated + ' 条');
            clearSelection();
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function batchDelete(hard = false) {
    const checked = [...document.querySelectorAll('.mem-check:checked')].map(c => parseInt(c.value));
    if (checked.length === 0) { showManageMsg('error', '请先勾选要删除的记忆'); return; }
    const confirmMsg = hard
        ? '确定永久删除选中的 ' + checked.length + ' 条已归档记忆？合并来源会受到保护，此操作不可恢复！'
        : '确定删除选中的 ' + checked.length + ' 条活跃记忆？删除后可恢复。';
    if (!confirm(confirmMsg)) return;
    try {
        const resp = await fetch('/api/memories/batch-delete', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ids: checked, soft: !hard})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const action = hard ? '永久删除' : '删除';
            const protectedCount = data.protected || 0;
            const skipped = checked.length - data.deleted - protectedCount;
            const details = [];
            if (protectedCount > 0) details.push('保护 ' + protectedCount + ' 条合并来源');
            if (skipped > 0) details.push('跳过 ' + skipped + ' 条');
            const detailText = details.length > 0 ? '，' + details.join('，') : '';
            const messageType = data.deleted > 0 ? 'success' : 'warning';
            const prefix = data.deleted > 0 ? '✅ 已' : '⚠️ 未';
            showManageMsg(messageType, prefix + action + ' ' + data.deleted + ' 条' + detailText);
            clearSelection();
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function batchRestore() {
    const checked = [...document.querySelectorAll('.mem-check:checked')].map(c => parseInt(c.value));
    if (checked.length === 0) { showManageMsg('error', '请先勾选要恢复的记忆'); return; }
    if (currentMemoryStatus !== 'archived') {
        showManageMsg('error', '只能在已归档页面批量恢复');
        return;
    }
    if (!confirm('确定恢复选中的 ' + checked.length + ' 条已归档记忆？')) return;
    try {
        const resp = await fetch('/api/memories/batch-restore', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ids: checked})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const skipped = checked.length - data.restored;
            const skippedText = skipped > 0 ? '，跳过 ' + skipped + ' 条' : '';
            const messageType = data.restored > 0 ? 'success' : 'warning';
            const prefix = data.restored > 0 ? '✅ 已恢复 ' : '⚠️ 未恢复 ';
            showManageMsg(messageType, prefix + data.restored + ' 条' + skippedText);
            clearSelection();
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

function toggleAll() {
    const val = event.target.checked;
    document.querySelectorAll('.mem-check:not(:disabled)').forEach(c => c.checked = val);
    document.getElementById('selectAll').checked = val;
    document.getElementById('selectAllHead').checked = val;
    updateFloatingBar();
}

// 监听勾选变化，更新浮动操作栏
function updateFloatingBar() {
    const checked = document.querySelectorAll('.mem-check:checked').length;
    const floatingBar = document.getElementById('floatingBar');
    const countEl = document.getElementById('selectedCount');
    
    if (checked > 0) {
        countEl.textContent = checked;
        floatingBar.style.display = 'flex';
        document.getElementById('activeSelectionActions').style.display = currentMemoryStatus === 'active' ? 'flex' : 'none';
        document.getElementById('archivedSelectionActions').style.display = currentMemoryStatus === 'archived' ? 'flex' : 'none';
    } else {
        floatingBar.style.display = 'none';
    }
}

function clearSelection() {
    document.querySelectorAll('.mem-check').forEach(c => c.checked = false);
    document.getElementById('selectAll').checked = false;
    document.getElementById('selectAllHead').checked = false;
    updateFloatingBar();
}

function showManageMsg(type, text) {
    const container = document.getElementById('manage-msg');
    if (manageMsgTimer) clearTimeout(manageMsgTimer);
    const message = document.createElement('div');
    message.className = 'msg msg-' + type;
    message.textContent = text;
    container.replaceChildren(message);
    manageMsgTimer = setTimeout(() => {
        container.replaceChildren();
        manageMsgTimer = null;
    }, 4000);
}

// ============================================
// 查看合并来源
// ============================================
async function showMergeSource(id) {
    const mem = allMemories.find(m => m.id === id);
    if (!mem || !mem.merged_from || mem.merged_from.length === 0) {
        showManageMsg('error', '没有合并来源信息');
        return;
    }
    
    try {
        const resp = await fetch('/api/memories?active_only=false');
        const data = await resp.json();
        const allMems = data.memories || [];
        
        const sources = mem.merged_from.map(srcId => {
            const srcMem = allMems.find(m => m.id === srcId);
            return { content: srcMem ? srcMem.content : '(已删除)' };
        });
        
        let html = '<h3>合并来源</h3>';
        html += '<p style="color:var(--text-light);margin-bottom:16px;">以下 ' + sources.length + ' 条碎片被合并成了这条事件记忆：</p>';
        sources.forEach((src, i) => {
            html += '<div class="source-item"><b>第' + (i + 1) + '条</b><br>' + escapeHtml(src.content) + '</div>';
        });
        html += '<div class="modal-actions"><button class="btn btn-secondary" onclick="closeMergeSourceModal()">关闭</button></div>';
        
        document.getElementById('mergeSourceContent').innerHTML = html;
        document.getElementById('mergeSourceModal').style.display = 'flex';
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

function closeMergeSourceModal() {
    document.getElementById('mergeSourceModal').style.display = 'none';
}

async function showVersionChain(id) {
    try {
        const resp = await fetch('/api/memories?active_only=false');
        const data = await resp.json();
        const memories = data.memories || [];
        const byId = new Map(memories.map(m => [m.id, m]));
        let current = byId.get(id);
        if (!current) {
            showManageMsg('error', '没有版本链信息');
            return;
        }

        const visited = new Set();
        let predecessor = memories.find(m => m.superseded_by === current.id);
        while (predecessor && !visited.has(predecessor.id)) {
            visited.add(current.id);
            current = predecessor;
            predecessor = memories.find(m => m.superseded_by === current.id);
        }

        const chain = [];
        visited.clear();
        while (current && !visited.has(current.id)) {
            chain.push(current);
            visited.add(current.id);
            current = current.superseded_by == null ? null : byId.get(current.superseded_by);
        }

        let html = '<h3>记忆版本链</h3>';
        html += '<p style="color:var(--text-light);margin-bottom:16px;">旧版本保留原文，默认召回只使用活跃版本。</p>';
        chain.forEach((memory, index) => {
            const status = memory.is_active === false ? '已取代' : '活跃';
            html += '<div class="source-item"><b>版本 ' + (index + 1) + ' · ' + status + '</b><br>' +
                escapeHtml(memory.content) + '</div>';
        });
        html += '<div class="modal-actions"><button class="btn btn-secondary" onclick="closeMergeSourceModal()">关闭</button></div>';
        document.getElementById('mergeSourceContent').innerHTML = html;
        document.getElementById('mergeSourceModal').style.display = 'flex';
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function undoSupersede(id) {
    if (!confirm('确定撤销取代？\n\n旧记忆会恢复为活跃状态，新记忆会保留。')) {
        return;
    }
    try {
        const resp = await fetch('/api/memories/' + id + '/undo-supersede', { method: 'POST' });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            closeMergeSourceModal();
            showManageMsg('success', '✅ 已撤销取代，旧记忆恢复为活跃状态');
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

// ============================================
// 撤回合并
// ============================================
async function revertMerge(id) {
    const mem = allMemories.find(m => m.id === id);
    if (!mem || !mem.merged_from || mem.merged_from.length === 0) {
        showManageMsg('error', '没有合并来源，无法撤回');
        return;
    }
    
    if (!confirm('确定撤回合并？\n\n将恢复 ' + mem.merged_from.length + ' 条原始碎片，并删除当前事件记忆')) {
        return;
    }
    
    try {
        const resp = await fetch('/api/memories/' + id + '/revert-merge', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'}
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已撤回合并，恢复了 ' + data.restored + ' 条碎片');
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function batchRevertMerge() {
    const checked = [...document.querySelectorAll('.mem-check:checked')].map(c => parseInt(c.value));
    if (checked.length === 0) {
        showManageMsg('error', '请先勾选要撤回合并的记忆');
        return;
    }

    if (!confirm('确定撤回选中的 ' + checked.length + ' 条记忆的合并？\n\n符合条件的事件记忆将恢复其原始碎片并被删除；常驻记忆、非事件层或来源不完整的记忆将被安全跳过。')) {
        return;
    }

    try {
        const resp = await fetch('/api/memories/batch-revert-merge', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ids: checked})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const skippedText = data.skipped > 0 ? '（跳过 ' + data.skipped + ' 条）' : '';
            showManageMsg('success', '✅ 已解除 ' + data.reverted + ' 条合并，恢复了 ' + data.restored + ' 条碎片' + skippedText);
            clearSelection();
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function revertAllMerges() {
    const candidates = (allMemories || []).filter(m => m.layer === 2 && m.is_active && m.merged_from && m.merged_from.length > 0 && !m.is_pinned);
    const countDesc = candidates.length > 0 ? '检测到当前约 ' + candidates.length + ' 条' : '将扫描所有';
    if (!confirm('确定一键解除所有合并事件？\n\n' + countDesc + '可拆解的活跃事件记忆。\n操作将恢复原始碎片并删除合并后的事件记录；常驻记忆、非事件或来源不完整的记忆将受到保护。\n（如果是多层嵌套合并，系统将自动自顶向下完全解开）')) {
        return;
    }

    try {
        const resp = await fetch('/api/memories/batch-revert-merge', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({all: true})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const skippedText = data.skipped > 0 ? '（跳过 ' + data.skipped + ' 条）' : '';
            showManageMsg('success', '✅ 一键解除完成：共解除 ' + data.reverted + ' 条合并事件，恢复了 ' + data.restored + ' 条碎片' + skippedText);
            clearSelection();
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

// ============================================
// 合并弹窗
// ============================================
function openMergeModal(draft = null, draftIndex = null) {
    const checked = draft?.source_ids || [...document.querySelectorAll('.mem-check:checked')].map(c => parseInt(c.value));
    if (checked.length < 2 && !draft) {
        showManageMsg('error', '请至少选择 2 条记忆进行合并');
        return;
    }
    mergeMemoryIds = [...checked];
    currentOrganizeDraftIndex = draftIndex;
    
    const selectedContents = checked.map(id => {
        const mem = allMemories.find(m => m.id === id);
        return mem ? mem.content : '';
    }).join('\n\n---\n\n');
    
    document.getElementById('mergeCount').textContent = checked.length;
    document.getElementById('mergeContent').value = draft?.content ?? selectedContents;
    document.getElementById('mergeContent').placeholder = '请编辑合并后的完整描述...';
    document.getElementById('mergeTitle').value = draft?.title || '';
    document.getElementById('mergeImportance').value = String(draft?.importance ?? 5);
    document.getElementById('mergeLayer').value = String(draft?.layer ?? 2);
    document.getElementById('consolidateModal').style.display = 'none';
    document.getElementById('mergeModal').style.display = 'flex';
}

function closeMergeModal(reopenOrganizer = true) {
    const cameFromOrganizer = currentOrganizeDraftIndex !== null;
    document.getElementById('mergeModal').style.display = 'none';
    mergeMemoryIds = [];
    currentOrganizeDraftIndex = null;
    if (cameFromOrganizer && reopenOrganizer) {
        document.getElementById('consolidateModal').style.display = 'flex';
    }
}

async function submitMemoryMerge(draft) {
    const resp = await fetch('/api/memories/merge', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            ids: draft.source_ids,
            title: draft.title || '',
            content: draft.content,
            importance: draft.importance ?? 5,
            layer: draft.layer ?? 2
        })
    });
    return await resp.json();
}

async function doMerge() {
    const checked = [...mergeMemoryIds];
    const title = document.getElementById('mergeTitle').value.trim();
    const content = document.getElementById('mergeContent').value.trim();
    const importance = parseInt(document.getElementById('mergeImportance').value);
    const layer = parseInt(document.getElementById('mergeLayer').value);
    
    if (!content) { showManageMsg('error', '请输入合并后的内容'); return; }
    try {
        const draftIndex = currentOrganizeDraftIndex;
        const data = await submitMemoryMerge({
            source_ids: checked,
            title,
            content,
            importance,
            layer
        });
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已合并 ' + data.merged + ' 条为新记忆');
            closeMergeModal(false);
            clearSelection();
            await loadMemories();
            if (draftIndex !== null) {
                organizeDrafts.splice(draftIndex, 1);
                renderOrganizeDrafts();
                document.getElementById('consolidateModal').style.display = 'flex';
            }
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function showCoreCandidates() {
    document.getElementById('stats').textContent = '候选分析中...';
    try {
        const resp = await fetch('/api/memories/core-candidates');
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
            return;
        }
        renderTable(data.candidates || []);
        const paginationEl = document.getElementById('mem-pagination');
        if (paginationEl) paginationEl.innerHTML = '';
        const stats = document.getElementById('stats');
        stats.textContent = '核心候选 ' + data.total + ' 条  ';
        const backLink = document.createElement('a');
        backLink.href = '#';
        backLink.textContent = '返回全部';
        backLink.addEventListener('click', event => {
            event.preventDefault();
            filterAndSort();
        });
        stats.appendChild(backLink);
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

async function promoteCandidate(id) {
    const title = document.getElementById('t_' + id)?.value || null;
    if (!confirm('确定将这条候选升级为核心记忆？')) return;
    try {
        const resp = await fetch('/api/memories/' + id + '/promote', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({title})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            showManageMsg('success', '✅ 已升级为核心记忆');
            await loadMemories();
            await showCoreCandidates();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

// ============================================
// 整理弹窗
// ============================================
function openConsolidateModal() {
    const selected = [...document.querySelectorAll('.mem-check:checked')]
        .map(checkbox => parseInt(checkbox.value));
    const selectedOption = document.getElementById('consolidateSelectedOption');
    selectedOption.disabled = selected.length < 2;
    selectedOption.textContent = '整理当前选中（' + selected.length + ' 条）';
    document.getElementById('consolidateSelectedCount').textContent = selected.length;
    document.getElementById('consolidateMode').value = selected.length >= 2 ? 'selected' : 'date';
    updateConsolidateMode();
    renderOrganizeDrafts();
    document.getElementById('consolidateModal').style.display = 'flex';
}

function closeConsolidateModal() {
    document.getElementById('consolidateModal').style.display = 'none';
}

function updateConsolidateMode() {
    const selectedMode = document.getElementById('consolidateMode').value === 'selected';
    document.getElementById('consolidateSelectedFields').style.display = selectedMode ? '' : 'none';
    document.getElementById('consolidateDateFields').style.display = selectedMode ? 'none' : '';
}

function renderOrganizeDrafts() {
    const container = document.getElementById('consolidateDrafts');
    const confirmAllButton = document.getElementById('confirmAllOrganizeBtn');
    const generateButton = document.getElementById('consolidateGenerateBtn');
    const bulkDraftCount = organizeDrafts.filter(draft => !draft.contains_core_source).length;
    confirmAllButton.style.display = bulkDraftCount ? '' : 'none';
    confirmAllButton.disabled = organizeConfirming;
    if (!generateButton.disabled) {
        generateButton.textContent = organizeDrafts.length ? '重新生成' : '生成预览';
        generateButton.className = organizeDrafts.length ? 'btn btn-secondary' : 'btn btn-primary';
    }
    if (!organizeDrafts.length) {
        container.innerHTML = '';
        return;
    }
    const disabled = organizeConfirming ? ' disabled' : '';
    container.innerHTML = '<h4 style="margin-bottom: 10px;">待确认草稿</h4>' + organizeDrafts.map((draft, index) => {
        const title = escapeHtml(draft.title || '未命名草稿');
        const content = escapeHtml(draft.content || '');
        const layer = LAYER_NAMES[draft.layer] || '事件';
        const sourceCount = Array.isArray(draft.source_ids) ? draft.source_ids.length : 0;
        const coreNotice = draft.contains_core_source ? ' · 含核心来源，需单独确认' : '';
        const error = draft.confirm_error
            ? `<div style="color:var(--danger); margin-bottom:10px;">确认失败：${escapeHtml(draft.confirm_error)}</div>`
            : '';
        return `
            <div class="card" style="margin-bottom: 10px; padding: 14px;">
                <div style="display:flex; justify-content:space-between; gap:12px; margin-bottom:8px;">
                    <strong>${title}</strong>
                    <span style="color:var(--text-muted); font-size:13px;">${sourceCount} 条来源 · 默认${layer} · 重要度 ${draft.importance ?? 5}${coreNotice}</span>
                </div>
                <div style="white-space:pre-wrap; line-height:1.6; margin-bottom:10px;">${content}</div>
                ${error}
                <div style="display:flex; justify-content:flex-end; gap:8px;">
                    <button class="btn btn-secondary btn-sm" onclick="skipOrganizeDraft(${index})"${disabled}>跳过</button>
                    <button class="btn btn-secondary btn-sm" onclick="editOrganizeDraft(${index})"${disabled}>编辑</button>
                    <button class="btn btn-primary btn-sm" onclick="confirmOrganizeDraft(${index})"${disabled}>确认</button>
                </div>
            </div>`;
    }).join('');
}

function skipOrganizeDraft(index) {
    if (organizeConfirming) return;
    organizeDrafts.splice(index, 1);
    renderOrganizeDrafts();
}

function editOrganizeDraft(index) {
    if (organizeConfirming) return;
    const draft = organizeDrafts[index];
    if (draft) openMergeModal(draft, index);
}

function setOrganizeConfirming(confirming) {
    organizeConfirming = confirming;
    document.getElementById('consolidateGenerateBtn').disabled = confirming;
    renderOrganizeDrafts();
}

async function confirmOrganizeDraft(index) {
    if (organizeConfirming) return;
    const draft = organizeDrafts[index];
    if (!draft) return;

    delete draft.confirm_error;
    setOrganizeConfirming(true);
    try {
        const data = await submitMemoryMerge(draft);
        if (data.error) {
            draft.confirm_error = data.error;
            showManageMsg('error', '❌ 确认失败：' + data.error);
        } else {
            organizeDrafts.splice(index, 1);
            await loadMemories();
            showManageMsg('success', '✅ 已确认草稿并合并 ' + data.merged + ' 条来源');
        }
    } catch(e) {
        draft.confirm_error = e.message;
        showManageMsg('error', '❌ 确认失败：' + e.message);
    } finally {
        setOrganizeConfirming(false);
    }
}

async function confirmAllOrganizeDrafts() {
    if (organizeConfirming || !organizeDrafts.length) return;
    const drafts = [...organizeDrafts];
    const bulkDrafts = drafts.filter(draft => !draft.contains_core_source);
    const coreDraftCount = drafts.length - bulkDrafts.length;
    if (!bulkDrafts.length) {
        showManageMsg('info', '含核心来源的草稿需要单独确认');
        return;
    }
    const coreNotice = coreDraftCount ? '；另有 ' + coreDraftCount + ' 组含核心来源，将保留待单独确认' : '';
    if (!confirm('将按当前草稿确认 ' + bulkDrafts.length + ' 组，写入 ' + bulkDrafts.length + ' 条记忆并归档各组来源' + coreNotice + '。继续？')) return;

    setOrganizeConfirming(true);
    const failed = [];
    let confirmed = 0;
    try {
        for (let index = 0; index < bulkDrafts.length; index++) {
            const draft = bulkDrafts[index];
            delete draft.confirm_error;
            document.getElementById('confirmAllOrganizeBtn').textContent = '确认中 ' + (index + 1) + '/' + bulkDrafts.length;
            try {
                const data = await submitMemoryMerge(draft);
                if (data.error) {
                    draft.confirm_error = data.error;
                    failed.push(draft);
                } else {
                    confirmed++;
                }
            } catch(e) {
                draft.confirm_error = e.message;
                failed.push(draft);
            }
        }
        organizeDrafts = drafts.filter(draft => draft.contains_core_source || failed.includes(draft));
        await loadMemories();
        if (failed.length) {
            const coreResult = coreDraftCount ? '，' + coreDraftCount + ' 组含核心来源待单独确认' : '';
            showManageMsg('error', '⚠️ 已确认 ' + confirmed + ' 组，' + failed.length + ' 组失败' + coreResult + '，原因已标在草稿上');
        } else if (coreDraftCount) {
            showManageMsg('success', '✅ 已确认 ' + confirmed + ' 组，' + coreDraftCount + ' 组含核心来源，已保留待单独确认');
        } else {
            showManageMsg('success', '✅ 已确认全部 ' + confirmed + ' 组草稿');
        }
    } finally {
        document.getElementById('confirmAllOrganizeBtn').textContent = '全部确认';
        setOrganizeConfirming(false);
    }
}

async function doConsolidate() {
    if (organizeConfirming) return;
    const mode = document.getElementById('consolidateMode').value;
    let payload;
    if (mode === 'selected') {
        const ids = [...document.querySelectorAll('.mem-check:checked')]
            .map(checkbox => parseInt(checkbox.value));
        if (ids.length < 2) {
            showManageMsg('error', '请至少选择 2 条记忆');
            return;
        }
        payload = {ids};
    } else {
        const startDate = document.getElementById('consolidateDateStart').value;
        const endDate = document.getElementById('consolidateDateEnd').value;
        if (!startDate || !endDate) {
            showManageMsg('error', '请选择开始和结束日期');
            return;
        }
        if (startDate > endDate) {
            showManageMsg('error', '开始日期不能晚于结束日期');
            return;
        }
        payload = {start_date: startDate, end_date: endDate};
    }

    if (organizeDrafts.length && !confirm('重新生成会丢弃当前 ' + organizeDrafts.length + ' 组待确认草稿。继续？')) return;

    const button = document.getElementById('consolidateGenerateBtn');
    organizeDrafts = [];
    renderOrganizeDrafts();
    button.disabled = true;
    button.textContent = '生成中...';
    showManageMsg('info', '正在生成整理草稿...');
    try {
        const resp = await fetch('/api/memories/consolidate', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
            button.disabled = false;
            button.textContent = '生成预览';
            return;
        }
        showManageMsg('info', data.status === 'already_running'
            ? '⏳ 整理任务正在运行中...'
            : '⏳ 正在生成整理草稿...');
        if (organizePollTimer) clearInterval(organizePollTimer);
        organizePollTimer = setInterval(async () => {
            try {
                const statusResp = await fetch('/api/memories/consolidate/status');
                const status = await statusResp.json();
                if (status.running) {
                    showManageMsg('info', '⏳ 整理进行中（' + (status.started_at || '') + '）...');
                    return;
                }
                clearInterval(organizePollTimer);
                organizePollTimer = null;
                button.disabled = false;
                button.textContent = '生成预览';
                if (status.error) {
                    showManageMsg('error', '❌ 整理失败: ' + status.error);
                } else if (status.result?.status === 'no_memories') {
                    showManageMsg('info', '📝 该时间段没有需要整理的碎片或事件记忆');
                } else if (status.result?.status === 'ok') {
                    organizeDrafts = status.result.drafts || [];
                    renderOrganizeDrafts();
                    document.getElementById('consolidateModal').style.display = 'flex';
                    showManageMsg('success', '✅ 已生成 ' + organizeDrafts.length + ' 条待确认草稿');
                }
            } catch(e) {
                clearInterval(organizePollTimer);
                organizePollTimer = null;
                button.disabled = false;
                button.textContent = '生成预览';
                showManageMsg('error', '❌ 状态查询失败: ' + e.message);
            }
        }, 3000);
    } catch(e) {
        button.disabled = false;
        button.textContent = '生成预览';
        showManageMsg('error', '❌ ' + e.message);
    }
}

// ============================================
// 清理归档碎片
// ============================================
async function cleanupOldFragments() {
    if (!confirm('确定清理30天前的归档碎片？受影响的整理记忆会同时结束撤回能力，此操作不可恢复。')) return;
    
    showManageMsg('info', '正在清理...');
    try {
        const resp = await fetch('/api/memories/cleanup-fragments', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({days: 30})
        });
        const data = await resp.json();
        if (data.error) {
            showManageMsg('error', '❌ ' + data.error);
        } else {
            const messageType = data.deleted > 0 ? 'success' : 'warning';
            const prefix = data.deleted > 0 ? '✅ 已清理 ' : '⚠️ 未清理 ';
            const revertText = data.revert_disabled > 0
                ? '，' + data.revert_disabled + ' 条整理记忆不再支持撤回'
                : '';
            showManageMsg(messageType, prefix + data.deleted + ' 条归档碎片' + revertText);
            loadMemories();
        }
    } catch(e) {
        showManageMsg('error', '❌ ' + e.message);
    }
}

// ============================================
// 导入功能
// ============================================
async function doTextImport() {
    const file = document.getElementById('txtFile').files[0];
    const text = document.getElementById('txtInput').value.trim();
    const skip = document.getElementById('skipScore').checked;
    
    let content = '';
    if (file) {
        content = await file.text();
    } else if (text) {
        content = text;
    } else {
        showImportResult('error', '请先上传文件或输入文本');
        return;
    }
    
    const lines = content.split('\n').map(l => l.trim()).filter(l => l.length > 0);
    if (lines.length === 0) {
        showImportResult('error', '没有找到有效的记忆条目');
        return;
    }
    
    showImportResult('info', skip 
        ? '正在导入 ' + lines.length + ' 条记忆...' 
        : '正在为 ' + lines.length + ' 条记忆自动评分，请稍候...');
    
    try {
        const resp = await fetch('/import/text', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({lines: lines, skip_scoring: skip})
        });
        if (!resp.ok) {
            showImportResult('error', '❌ 导入失败：HTTP ' + resp.status + (resp.status === 401 ? '（登录已失效，请刷新页面重新登录）' : ''));
            return;
        }
        const data = await resp.json();
        if (data.error) {
            showImportResult('error', '❌ ' + data.error);
        } else {
            showImportResult('success', '✅ 导入完成！新增 ' + data.imported + ' 条，跳过 ' + data.skipped + ' 条（已存在），总计 ' + data.total + ' 条');
            // 刷新记忆列表
            loadMemories();
        }
    } catch(e) {
        showImportResult('error', '❌ 请求失败：' + e.message);
    }
}

async function previewJson() {
    const file = document.getElementById('jsonFile').files[0];
    const text = document.getElementById('jsonInput').value.trim();
    const preview = document.getElementById('jsonPreview');

    // 渲染前清旧状态；渲染后不能再调 clearImportResult()，它会把刚画好的预览一并清掉
    clearImportResult();
    pendingJsonData = null;

    let jsonStr = '';
    if (file) {
        jsonStr = await file.text();
    } else if (text) {
        jsonStr = text;
    } else {
        showImportResult('error', '请先上传文件或粘贴 JSON');
        return;
    }
    
    try {
        const parsed = JSON.parse(jsonStr);
        if (parsed.error) {
            showImportResult('error', '❌ 这份文件不是备份，是一条错误响应（' + parsed.error + '）。请回导出页面重新导出一份');
            preview.replaceChildren();
            return;
        }
        const mems = parsed.memories || [];
        if (mems.length === 0) {
            showImportResult('error', '❌ 没有找到 memories 字段，请确认这是从导出功能导出的文件');
            preview.replaceChildren();
            return;
        }
        
        pendingJsonData = parsed;
        const verTag = parsed.schema_version === 6
            ? '（v6 完整备份，含常驻标记与来源记录）'
            : parsed.schema_version === 5
            ? '（v5 完整备份，含来源记录）'
            : parsed.schema_version === 3
            ? '（v3 完整备份，含层级/日期/合并与版本关系）'
            : parsed.schema_version === 2
            ? '（v2 完整备份，含层级/日期/合并关系）'
            : '（旧版备份，将按碎片导入）';
        const summary = document.createElement('p');
        const summaryTitle = document.createElement('b');
        summaryTitle.textContent = '预览：共 ' + mems.length + ' 条记忆';
        summary.appendChild(summaryTitle);
        summary.appendChild(document.createTextNode(verTag));
        preview.appendChild(summary);

        const show = mems.slice(0, 10);
        show.forEach(m => {
            const item = document.createElement('div');
            item.className = 'preview-item';
            item.textContent = '权重 ' + (m.importance || '?') + ' | ' + String(m.content || '').substring(0, 80);
            preview.appendChild(item);
        });
        if (mems.length > 10) {
            const remaining = document.createElement('div');
            remaining.className = 'preview-item';
            remaining.style.color = '#999';
            remaining.textContent = '...还有 ' + (mems.length - 10) + ' 条';
            preview.appendChild(remaining);
        }
        preview.appendChild(document.createElement('br'));
        const confirmButton = document.createElement('button');
        confirmButton.className = 'btn btn-primary';
        confirmButton.textContent = '确认导入';
        confirmButton.addEventListener('click', confirmJsonImport);
        preview.appendChild(confirmButton);
    } catch(e) {
        showImportResult('error', '❌ JSON 格式错误：' + e.message);
        preview.replaceChildren();
    }
}

async function confirmJsonImport() {
    if (!pendingJsonData) {
        showImportResult('error', '请先预览');
        return;
    }
    
    showImportResult('info', '导入中...');
    
    try {
        const resp = await fetch('/import/memories', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(pendingJsonData)
        });
        if (!resp.ok) {
            showImportResult('error', '❌ 导入失败：HTTP ' + resp.status + (resp.status === 401 ? '（登录已失效，请刷新页面重新登录）' : ''));
            return;
        }
        const data = await resp.json();
        if (data.error) {
            showImportResult('error', '❌ ' + data.error);
        } else {
            let msg = '✅ 导入完成！新增 ' + data.imported + ' 条，跳过 ' + data.skipped + ' 条（已存在），总计 ' + data.total + ' 条';
            if (data.conflicts && data.conflicts.length) {
                msg += '\n⚠️ ' + data.conflicts.length + ' 条内容与库中多条记忆重复，未导入也未挂关系';
            }
            if (data.degraded && data.degraded.length) {
                msg += '\n⚠️ ' + data.degraded.length + ' 条合并关系因来源冲突未恢复（记忆本身已导入）';
            }
            if (data.pending_embeddings) {
                msg += '\nℹ️ ' + data.pending_embeddings + ' 条记忆待重算向量，可在维护面板执行 embedding 回填';
            }
            showImportResult(data.conflicts && data.conflicts.length || data.degraded && data.degraded.length ? 'info' : 'success', msg);
            loadMemories();
        }
        document.getElementById('jsonPreview').replaceChildren();
        pendingJsonData = null;
    } catch(e) {
        showImportResult('error', '❌ 请求失败：' + e.message);
    }
}

function showImportResult(type, text) {
    const container = document.getElementById('import-result');
    const message = document.createElement('div');
    message.className = 'msg msg-' + type;
    text.split('\n').forEach((line, index) => {
        if (index > 0) message.appendChild(document.createElement('br'));
        message.appendChild(document.createTextNode(line));
    });
    container.replaceChildren(message);
}

function clearImportResult() {
    document.getElementById('import-result').replaceChildren();
    document.getElementById('jsonPreview').replaceChildren();
}

// ============================================
// 导出功能
// ============================================
async function loadExportStats() {
    const el = document.getElementById('export-stats');
    if (!el) return;
    if (allMemories && allMemories.length > 0) {
        el.textContent = '当前共有 ' + allMemories.length + ' 条记忆';
        return;
    }
    try {
        const resp = await fetch('/api/memories');
        const data = await resp.json();
        allMemories = data.memories || [];
        el.textContent = '当前共有 ' + allMemories.length + ' 条记忆';
    } catch(e) {
        el.textContent = '无法加载统计';
    }
}

function showBrokenReferenceRepair(count) {
    const el = document.getElementById('export-repair');
    el.innerHTML = '<div class="msg msg-warning">⚠️ ' + count +
        ' 条记忆的合并来源已失效，修复后才能导出完整备份。<br>' +
        '<button class="btn btn-warning" onclick="repairBrokenReferences(' + count + ')">修复断裂引用</button></div>';
}

async function repairBrokenReferences(count) {
    const confirmMsg = '确定修复 ' + count + ' 条断裂引用？\n\n' +
        '将保留合并后的记忆，清除已经失效的来源关系；这些记忆将无法撤回合并。';
    if (!confirm(confirmMsg)) return;

    const el = document.getElementById('export-repair');
    try {
        const resp = await fetch('/api/memories/repair-broken-references', { method: 'POST' });
        const data = await resp.json();
        if (data.error) {
            el.innerHTML = '<div class="msg msg-error">❌ ' + escapeHtml(data.error) + '</div>';
            return;
        }
        const type = data.repaired > 0 ? 'success' : 'info';
        const text = data.repaired > 0
            ? '✅ 已修复 ' + data.repaired + ' 条断裂引用，请重新下载备份。'
            : '没有需要修复的断裂引用。';
        el.innerHTML = '<div class="msg msg-' + type + '">' + text + '</div>';
    } catch(e) {
        el.innerHTML = '<div class="msg msg-error">❌ 修复失败：' + escapeHtml(e.message) + '</div>';
    }
}

async function doExport() {
    // 用 fetch 走鉴权补丁（location.href 跳转不带 X-Gateway-Key，开启鉴权时会 401）
    try {
        const resp = await fetch('/export/memories');
        if (!resp.ok) {
            alert('导出失败：HTTP ' + resp.status + (resp.status === 401 ? '（登录已失效，请刷新页面重新登录）' : ''));
            return;
        }
        const data = await resp.json();
        if (data.code === 'broken_merge_references') {
            showBrokenReferenceRepair(data.count || 0);
            return;
        }
        if (data.error) { alert('导出失败: ' + data.error); return; }
        document.getElementById('export-repair').innerHTML = '';
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        const now = new Date();
        const ts = now.getFullYear() +
            String(now.getMonth()+1).padStart(2,'0') +
            String(now.getDate()).padStart(2,'0') + '_' +
            String(now.getHours()).padStart(2,'0') +
            String(now.getMinutes()).padStart(2,'0') +
            String(now.getSeconds()).padStart(2,'0');
        a.href = url;
        a.download = 'memories_backup_' + ts + '.json';
        a.click();
        URL.revokeObjectURL(url);
    } catch(e) {
        alert('导出失败: ' + e.message);
    }
}


// ============================================
// 对话记录功能
// ============================================
let convCurrentPage = 1;
let convIsSearchMode = false;
let convSearchQuery = '';
let convTrashMode = false;

async function loadConvStats() {
    const el = document.getElementById('conv-export-stats');
    try {
        const resp = await fetch('/api/conversations?page=1&per_page=1');
        const data = await resp.json();
        el.textContent = '当前共有 ' + (data.total || 0) + ' 个对话';
    } catch(e) {
        el.textContent = '无法加载统计';
    }
}

async function exportConversations() {
    try {
        const resp = await fetch("/api/conversations/export");
        const data = await resp.json();
        if (data.error) { alert("导出失败: " + data.error); return; }
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        const now = new Date();
        const ts = now.getFullYear() +
            String(now.getMonth()+1).padStart(2,"0") +
            String(now.getDate()).padStart(2,"0") + "_" +
            String(now.getHours()).padStart(2,"0") +
            String(now.getMinutes()).padStart(2,"0") +
            String(now.getSeconds()).padStart(2,"0");
        a.href = url;
        a.download = "conversations_backup_" + ts + ".json";
        a.click();
        URL.revokeObjectURL(url);
    } catch(e) { alert("导出失败: " + e.message); }
}

async function doConvImport() {
    const file = document.getElementById('convJsonFile').files[0];
    const text = document.getElementById('convJsonInput').value.trim();
    const resultEl = document.getElementById('conv-import-result');
    
    let jsonStr = '';
    if (file) { jsonStr = await file.text(); }
    else if (text) { jsonStr = text; }
    else { resultEl.innerHTML = '<div class="msg msg-error">请先上传文件或粘贴 JSON</div>'; return; }
    
    let records;
    try {
        records = JSON.parse(jsonStr);
        if (!Array.isArray(records)) records = records.records || records;
        if (!Array.isArray(records) || records.length === 0) {
            resultEl.innerHTML = '<div class="msg msg-error">❌ 没有找到有效的对话记录</div>';
            return;
        }
    } catch(e) {
        resultEl.innerHTML = '<div class="msg msg-error">❌ JSON 格式错误：' + e.message + '</div>';
        return;
    }
    
    if (!confirm('确定导入 ' + records.length + ' 条对话记录？')) return;
    
    // 分批导入（每批300条，避免超时）
    const BATCH_SIZE = 300;
    const totalBatches = Math.ceil(records.length / BATCH_SIZE);
    let totalImported = 0;
    let totalSkipped = 0;
    let failedBatches = 0;
    
    for (let i = 0; i < totalBatches; i++) {
        const batch = records.slice(i * BATCH_SIZE, (i + 1) * BATCH_SIZE);
        const progress = Math.round(((i + 1) / totalBatches) * 100);
        resultEl.innerHTML = `<div class="msg msg-info">导入中... 第 ${i + 1}/${totalBatches} 批（${progress}%）已导入 ${totalImported} 条</div>`;
        
        try {
            const resp = await fetch('/api/conversations/import', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(batch)
            });
            const data = await resp.json();
            if (data.error) {
                failedBatches++;
                console.error(`批次 ${i + 1} 导入失败:`, data.error);
            } else {
                totalImported += (data.imported || 0);
                totalSkipped += (data.skipped || 0);
            }
        } catch(e) {
            failedBatches++;
            console.error(`批次 ${i + 1} 请求失败:`, e);
        }
    }
    
    let msg = `✅ 导入完成！新增 ${totalImported} 条`;
    if (totalSkipped) msg += `，跳过 ${totalSkipped} 条（已存在）`;
    if (failedBatches) msg += `，${failedBatches} 批失败`;
    resultEl.innerHTML = `<div class="msg msg-success">${msg}</div>`;
    
    loadConvStats();
    loadConversationList(1);
    document.getElementById('convJsonFile').value = '';
    document.getElementById('convJsonInput').value = '';
}

// 加载对话列表（分页）
async function loadConversationList(page = 1, trash = false) {
    convCurrentPage = page;
    convTrashMode = trash;
    convIsSearchMode = false;
    convSearchQuery = '';
    document.getElementById('conv-search-input').value = '';
    document.getElementById('conv-search-status').textContent = '';
    document.getElementById('conv-list-title').textContent = trash ? '回收站' : '对话列表';
    document.getElementById('conv-search-card').style.display = trash ? 'none' : '';
    document.getElementById('conv-trash-toggle').textContent = trash ? '返回对话列表' : '回收站';
    
    const container = document.getElementById('conv-list-container');
    container.innerHTML = '<div style="text-align: center; color: var(--text-muted); padding: 20px 0;">加载中...</div>';
    
    try {
        const resp = await fetch('/api/conversations?page=' + page + '&per_page=20&deleted=' + trash);
        const data = await resp.json();
        if (data.error) {
            container.innerHTML = '<div style="color: var(--error); padding: 20px 0;">加载失败: ' + data.error + '</div>';
            return;
        }
        renderConvList(data.conversations, false, trash);
        renderConvPagination(data.page, data.total_pages, data.total, trash);
        document.getElementById('conv-list-count').textContent = `共 ${data.total} 个${trash ? '已删除' : ''}对话`;
    } catch(e) {
        container.innerHTML = '<div style="color: var(--error); padding: 20px 0;">请求失败: ' + e.message + '</div>';
    }
}

function toggleConversationTrash() {
    closeConvDetail();
    loadConversationList(1, !convTrashMode);
}

// 搜索对话
async function searchConversations() {
    const query = document.getElementById('conv-search-input').value.trim();
    if (!query) { loadConversationList(1); return; }
    
    convIsSearchMode = true;
    convSearchQuery = query;
    
    const container = document.getElementById('conv-list-container');
    const statusEl = document.getElementById('conv-search-status');
    container.innerHTML = '<div style="text-align: center; color: var(--text-muted); padding: 20px 0;">搜索中...</div>';
    
    try {
        const resp = await fetch('/api/chat/search?q=' + encodeURIComponent(query) + '&limit=20&offset=0');
        if (resp.status === 404) { statusEl.textContent = '搜索功能暂未启用'; container.innerHTML = ''; return; }
        const data = await resp.json();
        if (data.error) {
            container.innerHTML = '<div style="color: var(--error); padding: 20px 0;">' + data.error + '</div>';
            return;
        }
        statusEl.textContent = `搜索"${query}"找到 ${data.total} 个对话`;
        document.getElementById('conv-list-title').textContent = '搜索结果';
        document.getElementById('conv-list-count').textContent = `${data.total} 个结果`;
        renderConvList(data.results, true);
        // 搜索结果的简易分页
        document.getElementById('conv-pagination').innerHTML = data.total > 20 
            ? `<span style="color: var(--text-muted); font-size: 13px;">显示前 20 条结果，共 ${data.total} 条</span>` 
            : '';
    } catch(e) {
        container.innerHTML = '<div style="color: var(--error); padding: 20px 0;">搜索失败: ' + e.message + '</div>';
    }
}

function clearConvSearch() {
    document.getElementById('conv-search-input').value = '';
    document.getElementById('conv-search-status').textContent = '';
    loadConversationList(1);
}

// 渲染对话列表
function renderConvList(conversations, isSearch = false, trash = convTrashMode) {
    const container = document.getElementById('conv-list-container');
    
    if (!conversations || conversations.length === 0) {
        container.innerHTML = `<div style="text-align: center; color: var(--text-muted); padding: 40px 0;">${trash ? '回收站为空' : '暂无对话记录'}</div>`;
        return;
    }
    
    // 多选控制栏
    let html = `<div id="conv-batch-bar" style="display: flex; gap: 8px; align-items: center; padding: 8px 0; border-bottom: 1px solid var(--border); margin-bottom: 4px;">
        <label style="display: flex; align-items: center; gap: 4px; cursor: pointer; font-size: 13px;">
            <input type="checkbox" id="conv-select-all" onchange="toggleConvSelectAll(this.checked)"> 全选
        </label>
        ${trash
            ? `<button class="btn btn-sm conv-batch-action" onclick="batchRestoreConversations()" style="display: none; font-size: 12px;">恢复选中</button>
               <button class="btn btn-sm conv-batch-action" onclick="batchPermanentlyDeleteConversations()" style="display: none; font-size: 12px; color: var(--error);">${ICONS.trash(13)} 永久删除</button>`
            : `<button class="btn btn-sm conv-batch-action" onclick="batchDeleteConversations()" style="display: none; font-size: 12px;">${ICONS.trash(13)} 批量删除</button>
               <button class="btn btn-sm conv-batch-action" onclick="batchMergeSessions()" style="display: none; font-size: 12px;">${ICONS.gitMerge(13)} 合并到...</button>`}
        <span id="conv-selected-count" style="color: var(--text-muted); font-size: 12px; display: none;"></span>
    </div>`;
    
    for (const conv of conversations) {
        const sid = conv.session_id || conv.id;
        const title = escapeHtml(sid);
        const preview = escapeHtml(conv.title || conv.preview || '');
        const msgCount = conv.message_count || '';
        const totalTokens = conv.total_tokens || 0;
        const tokenStr = totalTokens > 0 ? (totalTokens >= 1000000 ? (totalTokens / 1000000).toFixed(1) + 'M' : totalTokens >= 1000 ? (totalTokens / 1000).toFixed(1) + 'K' : totalTokens) : '';
        const lastTime = trash ? conv.deleted_at : (conv.last_time || conv.updated_at || '');
        const timeStr = lastTime ? formatConvTime(lastTime) : '';
        
        html += `
        <div class="conv-item" style="display: flex; align-items: flex-start; padding: 12px; border-bottom: 1px solid var(--border); transition: background 0.15s;"
             onmouseover="this.style.background='var(--bg-hover, rgba(0,0,0,0.03))'" 
             onmouseout="this.style.background=''">
            <input type="checkbox" class="conv-checkbox" value="${escapeHtml(sid)}" 
                   onchange="updateConvSelectionCount()" 
                   style="margin-right: 10px; margin-top: 4px; cursor: pointer; flex-shrink: 0;">
            <div data-session-id="${escapeHtml(sid)}" style="flex: 1; min-width: 0; cursor: pointer;" onclick="openConvDetail(this.dataset.sessionId, ${trash})">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div style="flex: 1; min-width: 0;">
                        <div style="font-weight: 500; margin-bottom: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${title}</div>
                        <div style="color: var(--text-muted); font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${preview}</div>
                    </div>
                    <div style="text-align: right; flex-shrink: 0; margin-left: 12px;">
                        <div style="color: var(--text-muted); font-size: 12px;">${timeStr}</div>
                        ${msgCount ? `<div style="color: var(--text-muted); font-size: 12px; margin-top: 2px;">${msgCount} 条</div>` : ''}
                        ${tokenStr ? `<div style="color: var(--text-muted); font-size: 11px; margin-top: 2px;">${tokenStr}</div>` : ''}
                    </div>
                </div>
            </div>
        </div>`;
    }
    
    container.innerHTML = html;
}

// 渲染分页
function renderConvPagination(currentPage, totalPages, total, trash = convTrashMode) {
    const container = document.getElementById('conv-pagination');
    if (totalPages <= 1) { container.innerHTML = ''; return; }
    
    let html = '';
    html += `<button class="btn btn-sm" onclick="loadConversationList(${currentPage - 1}, ${trash})" ${currentPage <= 1 ? 'disabled' : ''}>上一页</button>`;
    
    // 页码按钮（最多显示5个）
    let startPage = Math.max(1, currentPage - 2);
    let endPage = Math.min(totalPages, startPage + 4);
    if (endPage - startPage < 4) startPage = Math.max(1, endPage - 4);
    
    for (let i = startPage; i <= endPage; i++) {
        html += `<button class="btn btn-sm${i === currentPage ? ' btn-primary' : ''}" onclick="loadConversationList(${i}, ${trash})">${i}</button>`;
    }
    
    html += `<button class="btn btn-sm" onclick="loadConversationList(${currentPage + 1}, ${trash})" ${currentPage >= totalPages ? 'disabled' : ''}>下一页</button>`;
    html += `<span style="color: var(--text-muted); font-size: 12px; margin-left: 8px;">${currentPage}/${totalPages}</span>`;
    
    container.innerHTML = html;
}

// 打开对话详情
let convDetailSessionId = '';
let convDetailLoadedCount = 0;
let convDetailTrashMode = false;

async function openConvDetail(sessionId, trash = false) {
    const panel = document.getElementById('conv-detail-panel');
    const titleEl = document.getElementById('conv-detail-title');
    const messagesEl = document.getElementById('conv-detail-messages');
    
    convDetailSessionId = sessionId;
    convDetailTrashMode = trash;
    convDetailLoadedCount = 0;
    panel.style.display = 'block';
    titleEl.textContent = '加载中...';
    messagesEl.innerHTML = '<div style="text-align: center; color: var(--text-muted); padding: 20px 0;">加载中...</div>';
    panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    
    await loadConvMessages(sessionId, false, trash);
}

async function loadConvMessages(sessionId, append = false, trash = convDetailTrashMode) {
    const titleEl = document.getElementById('conv-detail-title');
    const messagesEl = document.getElementById('conv-detail-messages');
    const offset = append ? convDetailLoadedCount : 0;
    
    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(sessionId)}/messages?limit=50&offset=${offset}&deleted=${trash}`);
        const data = await resp.json();
        
        if (data.error) {
            messagesEl.innerHTML = '<div style="color: var(--error);">' + data.error + '</div>';
            return;
        }
        
        const messages = data.messages || [];
        const total = data.total || messages.length;
        
        if (!append) {
            convDetailLoadedCount = 0;
        }
        convDetailLoadedCount += messages.length;
        
        titleEl.textContent = `${trash ? '回收站' : '对话'}详情（${convDetailLoadedCount} / ${total} 条消息）`;
        
        // 渲染消息
        let html = '';
        if (!append) {
            html += `<div style="margin-bottom: 12px; display: flex; gap: 8px; justify-content: flex-end;">
                ${trash
                    ? `<button class="btn btn-sm" data-session-id="${escapeHtml(sessionId)}" onclick="restoreConversation(this.dataset.sessionId)">恢复整段删除</button>
                       <button class="btn btn-sm" data-session-id="${escapeHtml(sessionId)}" onclick="permanentlyDeleteConversation(this.dataset.sessionId)" style="color: var(--error);">${ICONS.trash(13)} 永久删除回收站内容</button>`
                    : `<button class="btn btn-sm" data-session-id="${escapeHtml(sessionId)}" onclick="deleteConversation(this.dataset.sessionId)">${ICONS.trash(13)} 删除对话</button>`}
            </div>`;
        }
        
        for (const msg of messages) {
            const isUser = msg.role === 'user';
            const roleLabel = isUser ? '👤 用户' : '🤖 助手';
            const bgColor = isUser ? 'var(--bg-user, rgba(59,130,246,0.08))' : 'var(--bg-assistant, rgba(0,0,0,0.02))';
            const timeStr = msg.created_at ? formatConvTime(msg.created_at) : '';
            const msgId = msg.id || '';
            const content = escapeHtml(msg.content || '');
            
            html += `
            <div style="padding: 12px; margin-bottom: 8px; border-radius: 8px; background: ${bgColor}; position: relative;" id="msg-${msgId}">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <span style="font-weight: 500; font-size: 13px;">${roleLabel}</span>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="color: var(--text-muted); font-size: 12px;">${timeStr}</span>
                        ${msgId ? (trash
                            ? `<button class="btn btn-sm" onclick="restoreSingleMessage(${msgId})" style="font-size: 11px; padding: 2px 8px;">恢复</button><button class="btn btn-sm" onclick="permanentlyDeleteSingleMessage(${msgId})" style="font-size: 11px; padding: 2px 8px; color: var(--error);">永久删除</button>`
                            : `<button class="btn btn-sm" onclick="toggleEditMessage(${msgId})" style="font-size: 11px; padding: 2px 8px;">编辑</button><button class="btn btn-sm" onclick="deleteSingleMessage(${msgId})" style="font-size: 11px; padding: 2px 8px; color: var(--error);">删除</button>`
                        ) : ''}
                    </div>
                </div>
                <div class="msg-content" id="msg-content-${msgId}" style="white-space: pre-wrap; word-break: break-word; font-size: 14px; line-height: 1.6;">${content}</div>
                <div class="msg-edit" id="msg-edit-${msgId}" style="display: none;">
                    <textarea id="msg-textarea-${msgId}" style="width: 100%; min-height: 100px; padding: 8px; border: 1px solid var(--border); border-radius: 6px; font-size: 14px; line-height: 1.6; resize: vertical; font-family: inherit;">${content}</textarea>
                    <div style="margin-top: 8px; display: flex; gap: 8px; justify-content: flex-end;">
                        <button class="btn btn-sm" onclick="toggleEditMessage(${msgId})">取消</button>
                        <button class="btn btn-sm btn-primary" onclick="saveMessageEdit(${msgId})">保存</button>
                    </div>
                </div>
            </div>`;
        }
        
        // 加载更多按钮
        if (convDetailLoadedCount < total) {
            html += `<div style="text-align: center; padding: 16px 0;">
                <button class="btn btn-primary" data-session-id="${escapeHtml(sessionId)}" onclick="loadConvMessages(this.dataset.sessionId, true, ${trash})">
                    加载更多（还有 ${total - convDetailLoadedCount} 条）
                </button>
            </div>`;
        }
        
        if (append) {
            // 追加模式：去掉旧的"加载更多"按钮，加上新内容
            const oldLoadMore = messagesEl.querySelector('[onclick*="loadConvMessages"]');
            if (oldLoadMore) oldLoadMore.parentElement.remove();
            messagesEl.insertAdjacentHTML('beforeend', html);
        } else {
            messagesEl.innerHTML = html;
        }
    } catch(e) {
        if (!append) {
            messagesEl.innerHTML = '<div style="color: var(--error);">加载失败: ' + e.message + '</div>';
        }
    }
}

function closeConvDetail() {
    document.getElementById('conv-detail-panel').style.display = 'none';
}

// 编辑消息
function toggleEditMessage(msgId) {
    const contentEl = document.getElementById('msg-content-' + msgId);
    const editEl = document.getElementById('msg-edit-' + msgId);
    
    if (editEl.style.display === 'none') {
        contentEl.style.display = 'none';
        editEl.style.display = 'block';
    } else {
        contentEl.style.display = '';
        editEl.style.display = 'none';
    }
}

async function saveMessageEdit(msgId) {
    const textarea = document.getElementById('msg-textarea-' + msgId);
    const newContent = textarea.value.trim();
    if (!newContent) { alert('内容不能为空'); return; }
    
    try {
        const resp = await fetch(`/api/chat/messages/${msgId}`, {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ content: newContent })
        });
        if (resp.status === 404) { alert('消息编辑功能暂未启用'); return; }
        const data = await resp.json();
        if (data.error) {
            alert('保存失败: ' + data.error);
            return;
        }
        
        // 更新显示
        const contentEl = document.getElementById('msg-content-' + msgId);
        contentEl.textContent = newContent;
        toggleEditMessage(msgId);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

// 删除单条消息
async function deleteSingleMessage(msgId) {
    if (!confirm('确定删除这条消息？（可在回收站恢复）')) return;
    try {
        const resp = await fetch('/api/chat/messages/' + msgId, { method: 'DELETE' });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('删除失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        const msgEl = document.getElementById('msg-' + msgId);
        if (msgEl) msgEl.remove();
        const titleEl = document.getElementById('conv-detail-title');
        if (titleEl) {
            const m = titleEl.textContent.match(/(\d+)\s*\/\s*(\d+)/);
            if (m) {
                const loaded = parseInt(m[1]) - 1;
                const total = parseInt(m[2]) - 1;
                titleEl.textContent = `对话详情（${loaded} / ${total} 条消息）`;
            }
        }
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function restoreSingleMessage(msgId) {
    try {
        const resp = await fetch('/api/chat/messages/' + msgId + '/restore', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('恢复失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        await loadConvMessages(convDetailSessionId, false, true);
        await loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function permanentlyDeleteSingleMessage(msgId) {
    if (!confirm('确定永久删除这条消息？此操作不可撤销。')) return;
    try {
        const resp = await fetch('/api/chat/messages/' + msgId + '/permanent', { method: 'DELETE' });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('永久删除失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        await loadConvMessages(convDetailSessionId, false, true);
        await loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

// 删除对话
async function deleteConversation(sessionId) {
    if (!confirm('确定删除这个对话吗？（可在回收站恢复）')) return;
    
    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
        const data = await resp.json();
        if (data.error) {
            alert('删除失败: ' + data.error);
            return;
        }
        closeConvDetail();
        if (convIsSearchMode) {
            searchConversations();
        } else {
            loadConversationList(convCurrentPage);
        }
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function restoreConversation(sessionId) {
    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(sessionId)}/restore`, { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('恢复失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        closeConvDetail();
        loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function permanentlyDeleteConversation(sessionId) {
    if (!confirm('确定永久删除这个对话在回收站中的全部内容？此操作不可撤销。')) return;
    try {
        const resp = await fetch(`/api/conversations/${encodeURIComponent(sessionId)}/permanent`, { method: 'DELETE' });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('永久删除失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        closeConvDetail();
        loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

// 多选功能
function toggleConvSelectAll(checked) {
    document.querySelectorAll('.conv-checkbox').forEach(cb => { cb.checked = checked; });
    updateConvSelectionCount();
}

function updateConvSelectionCount() {
    const checked = document.querySelectorAll('.conv-checkbox:checked');
    const countEl = document.getElementById('conv-selected-count');
    const actionButtons = document.querySelectorAll('.conv-batch-action');
    const allCb = document.getElementById('conv-select-all');
    const allCheckboxes = document.querySelectorAll('.conv-checkbox');
    
    if (checked.length > 0) {
        countEl.style.display = '';
        countEl.textContent = `已选 ${checked.length} 个`;
        actionButtons.forEach(button => { button.style.display = ''; });
    } else {
        countEl.style.display = 'none';
        actionButtons.forEach(button => { button.style.display = 'none'; });
    }
    
    if (allCb) {
        allCb.checked = allCheckboxes.length > 0 && checked.length === allCheckboxes.length;
    }
}

async function batchDeleteConversations() {
    const checked = document.querySelectorAll('.conv-checkbox:checked');
    if (checked.length === 0) return;
    
    if (!confirm(`确定删除选中的 ${checked.length} 个对话吗？（可在回收站恢复）`)) return;
    
    const sessionIds = Array.from(checked).map(cb => cb.value);
    
    try {
        const resp = await fetch('/api/conversations/batch-delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_ids: sessionIds })
        });
        const data = await resp.json();
        if (data.error) {
            alert('批量删除失败: ' + data.error);
            return;
        }
        
        if (convIsSearchMode) {
            searchConversations();
        } else {
            loadConversationList(convCurrentPage);
        }
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function batchRestoreConversations() {
    const checked = document.querySelectorAll('.conv-checkbox:checked');
    if (checked.length === 0) return;
    const sessionIds = Array.from(checked).map(cb => cb.value);
    try {
        const resp = await fetch('/api/conversations/batch-restore', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_ids: sessionIds })
        });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('批量恢复失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        if (!data.restored) {
            alert('所选内容里没有整段删除的对话，请打开详情恢复单条消息。');
            return;
        }
        loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function batchPermanentlyDeleteConversations() {
    const checked = document.querySelectorAll('.conv-checkbox:checked');
    if (checked.length === 0) return;
    if (!confirm(`确定永久删除选中的 ${checked.length} 个回收站对话？此操作不可撤销。`)) return;
    const sessionIds = Array.from(checked).map(cb => cb.value);
    try {
        const resp = await fetch('/api/conversations/batch-permanent-delete', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_ids: sessionIds })
        });
        const data = await resp.json();
        if (!resp.ok || data.error) {
            alert('批量永久删除失败: ' + (data.error || 'HTTP ' + resp.status));
            return;
        }
        if (!data.deleted) {
            alert('所选内容已经不在回收站。');
            return;
        }
        loadConversationList(convCurrentPage, true);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function batchMergeSessions() {
    const checked = document.querySelectorAll('.conv-checkbox:checked');
    if (checked.length === 0) return;
    
    const targetId = prompt('输入目标 Session ID（所有选中的对话将合并到这个session）:', 'interlocked');
    if (!targetId) return;
    
    const sessionIds = Array.from(checked).map(cb => cb.value);
    
    if (!confirm(`确定将选中的 ${sessionIds.length} 个对话合并到「${targetId}」吗？\n\n此操作不可撤销。`)) return;
    
    try {
        const resp = await fetch('/api/admin/merge-sessions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source_ids: sessionIds, target_id: targetId })
        });
        const data = await resp.json();
        if (data.error) {
            alert('合并失败: ' + data.error);
            return;
        }
        
        alert(`合并完成！\n${data.merged_sessions} 个session → ${targetId}\n${data.merged_messages} 条消息\n${data.merged_token_records} 条token记录`);
        loadConversationList(convCurrentPage);
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

function formatConvTime(isoStr) {
    try {
        const d = new Date(isoStr);
        const now = new Date();
        const diffMs = now - d;
        const diffDays = Math.floor(diffMs / 86400000);
        
        if (diffDays === 0) {
            return d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
        } else if (diffDays === 1) {
            return '昨天';
        } else if (diffDays < 7) {
            return diffDays + '天前';
        } else {
            return d.toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' });
        }
    } catch(e) {
        return '';
    }
}

// ============================================
// 对话线管理
// ============================================

let _threadData = { threads: [], active_session_id: '' };
let _summaryEditSid = '';

async function loadThreads() {
    try {
        const [statusResp, threadsResp] = await Promise.all([
            fetch('/api/partition/status'),
            fetch('/api/partition/threads')
        ]);
        const status = await statusResp.json();
        const data = await threadsResp.json();
        _threadData = data;
        
        renderThreadStatus(status);
        renderThreadList(data.threads);
        updateCopyFromSelect(data.threads);
    } catch(e) {
        document.getElementById('thread-status').textContent = '加载失败: ' + e.message;
    }
}

function renderThreadStatus(status) {
    const el = document.getElementById('thread-status');
    if (!status.enabled) {
        el.innerHTML = '<span style="color: var(--danger);">⚠️ 分区缓存未启用（CACHE_PARTITION_ENABLED=false）</span>';
        return;
    }
    
    el.innerHTML = `
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px;">
            <div><strong>活跃对话线</strong><br><span style="font-size: 18px; color: var(--primary);">${escapeHtml(status.active_session_id || '未设置')}</span></div>
            <div><strong>轮转周期</strong><br>每 ${status.partition_x} 轮</div>
            <div><strong>摘要长度</strong><br>${status.summary_length} 字</div>
            <div><strong>A区起始轮</strong><br>第 ${status.a_start_round} 轮</div>
        </div>
    `;
}

function renderThreadList(threads) {
    const el = document.getElementById('thread-list');
    if (!threads || threads.length === 0) {
        el.innerHTML = '<div style="text-align: center; color: var(--text-muted); padding: 20px 0;">暂无对话线</div>';
        return;
    }
    
    let html = '';
    for (const t of threads) {
        const isActive = t.is_active;
        const sessionId = escapeHtml(t.session_id);
        const messageCount = Number(t.message_count) || 0;
        const tokens = t.chat_tokens > 0 ? (t.chat_tokens >= 1000 ? (t.chat_tokens / 1000).toFixed(1) + 'K' : t.chat_tokens) : '0';
        const summaryPreview = escapeHtml(t.summary ? (t.summary.substring(0, 80) + (t.summary.length > 80 ? '...' : '')) : '（无摘要）');
        const updatedStr = t.updated_at ? formatConvTime(t.updated_at) : '';
        
        html += `
        <div style="border: 1px solid ${isActive ? 'var(--primary)' : 'var(--border)'}; border-radius: 8px; padding: 14px; margin-bottom: 8px; ${isActive ? 'background: var(--bg-card); box-shadow: 0 0 0 1px var(--primary);' : ''}">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-weight: 600; font-size: 15px;">${sessionId}</span>
                    ${isActive ? '<span style="background: var(--primary); color: white; font-size: 11px; padding: 2px 8px; border-radius: 10px;">活跃</span>' : ''}
                </div>
                <div style="display: flex; gap: 6px;">
                    <button class="btn btn-sm" data-session-id="${sessionId}" onclick="renameThread(this.dataset.sessionId)">改名</button>
                    <button class="btn btn-sm" data-session-id="${sessionId}" onclick="openSummaryModal(this.dataset.sessionId)">摘要</button>
                    ${!isActive ? `<button class="btn btn-sm btn-primary" data-session-id="${sessionId}" onclick="switchThread(this.dataset.sessionId)">切换到此</button>` : ''}
                    ${!isActive ? `<button class="btn btn-sm" data-session-id="${sessionId}" data-message-count="${messageCount}" onclick="deleteThread(this.dataset.sessionId, Number(this.dataset.messageCount))" style="color: var(--error);">删除</button>` : ''}
                </div>
            </div>
            <div style="color: var(--text-muted); font-size: 13px; line-height: 1.5;">
                <div>${summaryPreview}</div>
                <div style="margin-top: 6px; display: flex; gap: 16px;">
                    <span>${messageCount} 条消息</span>
                    <span>${tokens}</span>
                    <span>摘要 ${t.summary_length} 字</span>
                    ${updatedStr ? `<span>更新于 ${updatedStr}</span>` : ''}
                </div>
            </div>
        </div>`;
    }
    
    el.innerHTML = html;
}

function updateCopyFromSelect(threads) {
    const sel = document.getElementById('new-thread-copy-from');
    // 保留第一个option
    sel.innerHTML = '<option value="">不继承，从零开始</option>';
    for (const t of threads) {
        if (t.summary_length > 0) {
            const sessionId = escapeHtml(t.session_id);
            sel.innerHTML += `<option value="${sessionId}">${sessionId} (${t.summary_length}字)</option>`;
        }
    }
}

async function createThread() {
    const newId = document.getElementById('new-thread-id').value.trim();
    const copyFrom = document.getElementById('new-thread-copy-from').value;
    const msgEl = document.getElementById('thread-create-msg');
    
    if (!newId) {
        msgEl.innerHTML = '<div style="color: var(--danger);">请输入对话线ID</div>';
        return;
    }
    
    try {
        const resp = await fetch('/api/partition/thread', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: newId, copy_summary_from: copyFrom })
        });
        const data = await resp.json();
        if (data.error) {
            msgEl.innerHTML = `<div style="color: var(--danger);">${data.error}</div>`;
            return;
        }
        
        const switchResp = await fetch('/api/partition/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: newId })
        });
        const switchData = await switchResp.json();
        if (switchData.error) {
            msgEl.innerHTML = `<div style="color: var(--danger);">创建成功，但切换失败: ${switchData.error}</div>`;
            loadThreads();
            return;
        }

        msgEl.innerHTML = `<div style="color: var(--success);">✅ 创建并切换成功${data.summary_length > 0 ? '（继承了' + data.summary_length + '字摘要）' : ''}</div>`;
        document.getElementById('new-thread-id').value = '';
        loadThreads();
    } catch(e) {
        msgEl.innerHTML = `<div style="color: var(--danger);">请求失败: ${e.message}</div>`;
    }
}

async function renameThread(oldId) {
    const newId = prompt(`请输入新的对话线ID（当前: ${oldId}）:`, oldId);
    if (!newId || newId.trim() === '' || newId.trim() === oldId) return;
    try {
        const resp = await fetch('/api/partition/thread/rename', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ old_id: oldId, new_id: newId.trim() })
        });
        const data = await resp.json();
        if (data.error) {
            alert('改名失败: ' + data.error);
            return;
        }
        loadThreads();
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function switchThread(sessionId) {
    if (!confirm(`确定切换到对话线「${sessionId}」吗？\n\n切换后所有平台的新消息将存入此对话线。`)) return;
    
    try {
        const resp = await fetch('/api/partition/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: sessionId })
        });
        const data = await resp.json();
        if (data.error) {
            alert('切换失败: ' + data.error);
            return;
        }
        loadThreads();
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function deleteThread(sessionId, messageCount) {
    let msg;
    if (messageCount > 0) {
        msg = `⚠️ 对话线「${sessionId}」包含 ${messageCount} 条消息。\n\n删除后对话线配置和摘要将被移除，消息本身不受影响但会失去对话线归属。\n\n确定删除？`;
    } else {
        msg = `确定删除对话线「${sessionId}」吗？\n\n这只会删除对话线配置和摘要。`;
    }
    if (!confirm(msg)) return;
    
    try {
        const resp = await fetch('/api/partition/thread/' + encodeURIComponent(sessionId), { method: 'DELETE' });
        const data = await resp.json();
        if (data.error) {
            alert('删除失败: ' + data.error);
            return;
        }
        loadThreads();
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function openSummaryModal(sessionId) {
    _summaryEditSid = sessionId;
    document.getElementById('summary-modal-sid').textContent = sessionId;
    
    // 获取完整摘要
    try {
        const resp = await fetch('/api/partition/status');
        const status = await resp.json();
        
        // 如果是活跃session就直接用status的摘要，否则单独获取
        let summary = '';
        if (sessionId === status.active_session_id) {
            summary = status.summary || '';
        } else {
            // 找对应thread的摘要
            const thread = _threadData.threads.find(t => t.session_id === sessionId);
            if (thread) summary = thread.summary || '';
        }
        
        document.getElementById('summary-editor').value = summary;
        updateSummaryCharCount();
        document.getElementById('summaryModal').style.display = 'flex';
    } catch(e) {
        alert('获取摘要失败: ' + e.message);
    }
}

function closeSummaryModal() {
    document.getElementById('summaryModal').style.display = 'none';
    _summaryEditSid = '';
}

function updateSummaryCharCount() {
    const text = document.getElementById('summary-editor').value;
    document.getElementById('summary-char-count').textContent = `${text.length} 字`;
}

// 绑定输入事件
document.addEventListener('DOMContentLoaded', () => {
    const editor = document.getElementById('summary-editor');
    if (editor) editor.addEventListener('input', updateSummaryCharCount);
});

async function saveSummary() {
    const summary = document.getElementById('summary-editor').value;
    
    try {
        const resp = await fetch('/api/partition/summary', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: _summaryEditSid, summary: summary })
        });
        const data = await resp.json();
        if (data.error) {
            alert('保存失败: ' + data.error);
            return;
        }
        
        closeSummaryModal();
        loadThreads();
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

async function clearSummary() {
    if (!confirm(`确定清空「${_summaryEditSid}」的摘要吗？此操作不可撤销。`)) return;
    
    try {
        const resp = await fetch('/api/partition/summary', {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: _summaryEditSid })
        });
        const data = await resp.json();
        if (data.error) {
            alert('清空失败: ' + data.error);
            return;
        }
        
        closeSummaryModal();
        loadThreads();
    } catch(e) {
        alert('请求失败: ' + e.message);
    }
}

// ============================================
// 记忆向量补算
// ============================================
let _backfillPollTimer = null;

async function startBackfillMemoryEmbeddings() {
    const btn = document.getElementById('backfillMemBtn');
    const status = document.getElementById('backfill-mem-status');
    btn.disabled = true;
    status.textContent = '正在启动记忆补算...';
    try {
        const resp = await fetch('/api/admin/backfill-memory-embeddings', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok || data.error) throw new Error(data.error || `服务器错误 (${resp.status})`);
        await pollBackfillStatus();
    } catch (e) {
        status.textContent = '补算启动失败：' + e.message;
        btn.disabled = false;
    }
}

async function pollBackfillStatus() {
    const btn = document.getElementById('backfillMemBtn');
    const status = document.getElementById('backfill-mem-status');
    const progress = document.getElementById('backfill-mem-progress');
    try {
        const resp = await fetch('/api/admin/backfill-memory-embeddings/status');
        if (!resp.ok) throw new Error(`服务器错误 (${resp.status})`);
        const data = await resp.json();
        const countsKnown = Number.isInteger(data.remaining) && Number.isInteger(data.cumulative_embedded);
        progress.style.display = countsKnown ? '' : 'none';
        if (countsKnown) {
            progress.max = Math.max(1, data.cumulative_embedded + data.remaining);
            progress.value = data.cumulative_embedded;
        }
        const reason = !data.enabled ? '记忆系统未开启' :
            !data.vector_enabled ? '记忆向量未开启' :
            !data.key_configured ? '未配置向量密钥' :
            data.embedding_error ? data.embedding_error :
            !data.embedding_ready ? '向量迁移待确认' :
            data.running ? '正在补算' :
            data.error ? `补算出错：${data.error}` :
            data.remaining === 0 ? '活跃记忆已补齐' : '等待补算';
        status.textContent = (countsKnown
            ? `活跃记忆已有向量 ${data.cumulative_embedded} 条，待补 ${data.remaining} 条；`
            : '活跃记忆向量数量暂不可用；') + reason;
        btn.disabled = !data.enabled || !data.vector_enabled || !data.key_configured || !data.embedding_ready || data.running;
        if (data.running && !_backfillPollTimer) {
            _backfillPollTimer = setInterval(pollBackfillStatus, 2000);
        } else if (!data.running && _backfillPollTimer) {
            clearInterval(_backfillPollTimer);
            _backfillPollTimer = null;
        }
    } catch (e) {
        status.textContent = '读取记忆补算状态失败：' + e.message;
        btn.disabled = false;
    }
}

let _conversationBackfillPollTimer = null;

async function startBackfillConversationEmbeddings() {
    const btn = document.getElementById('backfillConvBtn');
    const status = document.getElementById('backfill-conv-status');
    btn.disabled = true;
    status.textContent = '正在唤醒对话补算...';
    try {
        const resp = await fetch('/api/admin/rebuild-conversation-search', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok || data.error) throw new Error(data.error || `服务器错误 (${resp.status})`);
        await pollConversationBackfillStatus();
    } catch (e) {
        status.textContent = '唤醒失败：' + e.message;
        btn.disabled = false;
    }
}

async function pollConversationBackfillStatus() {
    const btn = document.getElementById('backfillConvBtn');
    const status = document.getElementById('backfill-conv-status');
    const progress = document.getElementById('backfill-conv-progress');
    try {
        const resp = await fetch('/api/admin/conversation-embedding-status');
        if (!resp.ok) throw new Error(`服务器错误 (${resp.status})`);
        const data = await resp.json();
        const countsKnown = Number.isInteger(data.remaining) && Number.isInteger(data.cumulative_embedded);
        progress.style.display = countsKnown ? '' : 'none';
        if (countsKnown) {
            progress.max = Math.max(1, data.cumulative_embedded + data.remaining);
            progress.value = data.cumulative_embedded;
        }
        const reason = !data.enabled ? '对话召回未开启' :
            !data.key_configured ? '未配置向量密钥' :
            data.embedding_error ? data.embedding_error :
            !data.embedding_ready ? '向量迁移待确认' :
            data.running ? '正在补算' :
            data.stopped_reason ? `本轮已停止：${data.stopped_reason}${data.last_error ? '；' + data.last_error : ''}` :
            data.remaining === 0 ? '已补齐' : '等待补算';
        status.textContent = (countsKnown
            ? `已有向量 ${data.cumulative_embedded} 条，待补 ${data.remaining} 条，关键词索引待补 ${data.content_tsv_remaining ?? '?'} 条；`
            : '对话向量数量暂不可用；') + reason;
        btn.disabled = !data.enabled || !data.key_configured || !data.embedding_ready || data.running;
        if (data.running && !_conversationBackfillPollTimer) {
            _conversationBackfillPollTimer = setInterval(pollConversationBackfillStatus, 2000);
        } else if (!data.running && _conversationBackfillPollTimer) {
            clearInterval(_conversationBackfillPollTimer);
            _conversationBackfillPollTimer = null;
        }
    } catch (e) {
        status.textContent = '读取对话补算状态失败：' + e.message;
        btn.disabled = false;
    }
}


// ============================================
// 设置面板
// ============================================

let _settingsLoaded = false;
let _modelList = [];
let _loadedVectorDimensions = {};
let _loadedVectorPresence = {};
let _loadedEmbeddingState = {};
let _loadedEmbeddingSettings = {};

// 所有需要读写的字段 key（开源版：EMBEDDING_API_KEY + EMBEDDING_BASE_URL）
const _SETTINGS_FIELDS = {
    str: ['API_BASE_URL', 'API_KEY', 'DEFAULT_MODEL', 'MEMORY_API_KEY', 'MEMORY_MODEL',
          'CACHE_SUMMARY_MODEL', 'CACHE_TTL', 'CACHE_PARTITION_TRIGGER', 'EMBEDDING_API_KEY', 'EMBEDDING_BASE_URL', 'EMBEDDING_MODEL', 'REASONING_EFFORT', 'RERANK_MODEL', 'RERANK_BASE_URL', 'RERANK_API_KEY',
          'HEARTBEAT_SESSION_ID', 'HEARTBEAT_QUIET_START', 'HEARTBEAT_QUIET_END', 'HEARTBEAT_WEATHER_CITY', 'HEARTBEAT_MAX_THINKING_LEVEL', 'XHS_COOKIE'],
    int: ['MAX_MEMORIES_INJECT', 'MAX_CONVERSATIONS_INJECT', 'MEMORY_EXTRACT_INTERVAL', 'CACHE_PARTITION_X', 'CACHE_PARTITION_WINDOW', 'CACHE_SUMMARY_BUDGET_CHARS', 'EMBEDDING_DIM',
          'HEARTBEAT_MAX_UNREAD', 'HEARTBEAT_BASE_COOLDOWN_MINUTES', 'HEARTBEAT_SURF_DAILY_LIMIT', 'HEARTBEAT_SURF_MAX_STEPS'],
    float: ['MIN_SCORE_THRESHOLD', 'CONVERSATION_MIN_SCORE_THRESHOLD',
            'MEMORY_SEEN_TTL_HOURS', 'CONVERSATION_SEEN_TTL_HOURS'],
    bool: ['MEMORY_ENABLED', 'MEMORY_SOURCE_DEDUPE_ENABLED', 'CONVERSATION_RECALL_ENABLED', 'CACHE_PARTITION_ENABLED', 'MEMORY_VECTOR_ENABLED', 'FORCE_STREAM', 'MEMORY_RERANK_ENABLED', 'CONVERSATION_RERANK_ENABLED',
           'HEARTBEAT_ENABLED'],
    range: ['MEMORY_HW_KEYWORD', 'MEMORY_HW_SEMANTIC', 'MEMORY_HW_IMPORTANCE',
            'MEMORY_HW_RECENCY', 'MEMORY_SEMANTIC_THRESHOLD',
            'CONVERSATION_HW_KEYWORD', 'CONVERSATION_HW_SEMANTIC',
            'CONVERSATION_HW_RECENCY'],
    text: ['systemPrompt'],
};

const _MODEL_COMBOS = ['DEFAULT_MODEL', 'MEMORY_MODEL', 'CACHE_SUMMARY_MODEL'];

// 触发模式联动：time模式才显示时间窗口字段
function _togglePartitionWindow(trigger) {
    const el = document.getElementById('field-CACHE_PARTITION_WINDOW');
    if (el) el.style.display = trigger === 'time' ? '' : 'none';
}

async function loadSettings() {
    try {
        const resp = await fetch('/api/settings');
        const data = await resp.json();
        if (data.error) { showSettingsMsg('error', '加载失败: ' + data.error); return; }
        const s = data.settings;

        // 字符串字段
        _SETTINGS_FIELDS.str.forEach(k => {
            const el = document.getElementById('set-' + k);
            if (el) el.value = s[k] || '';
        });
        // 打码字段提示
        ['API_KEY', 'MEMORY_API_KEY', 'EMBEDDING_API_KEY', 'RERANK_API_KEY', 'XHS_COOKIE'].forEach(k => {
            const hint = document.getElementById('set-' + k + '-hint');
            if (hint && s[k]) hint.textContent = '当前: ' + s[k];
        });
        // 整数
        _SETTINGS_FIELDS.int.forEach(k => {
            const el = document.getElementById('set-' + k);
            if (el) el.value = s[k];
        });
        _loadedVectorDimensions = data.vector_dimensions || {};
        _loadedVectorPresence = data.vector_presence;
        _loadedEmbeddingState = data.embedding_state || {};
        _loadedEmbeddingSettings = {
            base: s.EMBEDDING_BASE_URL || '',
            model: s.EMBEDDING_MODEL || '',
            dim: s.EMBEDDING_DIM,
        };
        const dimEl = document.getElementById('set-EMBEDDING_DIM');
        const detection = _loadedEmbeddingState.detection;
        const detected = detection && !detection.reprobe;
        const source = _loadedEmbeddingState.source;
        const targetBase = (s.EMBEDDING_BASE_URL || '').trim().replace(/\/+$/, '');
        const targetModel = (s.EMBEDDING_MODEL || '').trim();
        const addressOnlyPending = !_loadedEmbeddingState.error && !_loadedEmbeddingState.ready &&
            Array.isArray(source) && source[0] !== targetBase &&
            source[1] === targetModel && source[2] === s.EMBEDDING_DIM &&
            detected && detection.base_url === targetBase &&
            detection.model === targetModel && detection.dimension === s.EMBEDDING_DIM &&
            Object.values(_loadedVectorDimensions).every(dim => dim === s.EMBEDDING_DIM) &&
            _loadedVectorPresence && Object.values(_loadedVectorPresence).some(Boolean);
        if (detected && dimEl) dimEl.value = detection.dimension;
        if (dimEl) dimEl.disabled = !!(detected && detection.no_dimensions);
        const hint = document.getElementById('embedding-detection-hint');
        if (hint) hint.textContent = _loadedEmbeddingState.error || (detected
            ? `检测到 ${detection.dimension} 维` +
              (detection.no_dimensions ? '，该模型当前不接受维度参数。' : '。') +
              (!_loadedEmbeddingState.ready
                  ? (addressOnlyPending ? '可确认重算，或在确认同一模型后保留旧向量。'
                                        : '保存并确认后会清空旧向量并补算。')
                  : '')
            : (!_loadedEmbeddingState.ready ? '向量待检测或迁移，当前只用关键词。发一条消息后再回这里查看。'
                                             : '首次向量请求会检测实际维度；需要迁移时，在这里确认后补算。'));
        const redetectBtn = document.getElementById('redetect-embedding-btn');
        if (redetectBtn) redetectBtn.style.display = detected ? '' : 'none';
        const retainOption = document.getElementById('retain-embedding-vectors-option');
        if (retainOption) retainOption.style.display = addressOnlyPending ? '' : 'none';
        for (const key of ['EMBEDDING_BASE_URL', 'EMBEDDING_MODEL']) {
            const field = document.getElementById('set-' + key);
            if (field) field.oninput = () => {
                if (dimEl) dimEl.disabled = false;
                if (retainOption) retainOption.style.display = 'none';
            };
        }
        if (dimEl) dimEl.oninput = () => { if (retainOption) retainOption.style.display = 'none'; };
        // 浮点
        _SETTINGS_FIELDS.float.forEach(k => {
            const el = document.getElementById('set-' + k);
            if (el) el.value = s[k];
        });
        // 布尔（checkbox）
        _SETTINGS_FIELDS.bool.forEach(k => {
            const el = document.getElementById('set-' + k);
            if (el) el.checked = !!s[k];
        });
        // 滑块
        _SETTINGS_FIELDS.range.forEach(k => {
            const el = document.getElementById('set-' + k);
            if (el) { el.value = s[k]; updateSliderVal(k); }
        });
        const phrasesEl = document.getElementById('set-MEMORY_PHRASES');
        if (phrasesEl) phrasesEl.value = s.MEMORY_PHRASES || '';
        // 长文本
        const promptEl = document.getElementById('set-systemPrompt');
        if (promptEl) {
            promptEl.value = s.systemPrompt || '';
            updatePromptCount();
        }
        // REASONING_EFFORT 下拉
        const reEl = document.getElementById('set-REASONING_EFFORT');
        if (reEl) reEl.value = s.REASONING_EFFORT || '';

        // CACHE_PARTITION_TRIGGER 下拉 + 联动时间窗口字段
        const triggerEl = document.getElementById('set-CACHE_PARTITION_TRIGGER');
        if (triggerEl) {
            triggerEl.value = s.CACHE_PARTITION_TRIGGER || 'rounds';
            _togglePartitionWindow(triggerEl.value);
            triggerEl.onchange = () => _togglePartitionWindow(triggerEl.value);
        }

        // 加载模型列表（首次）
        if (!_settingsLoaded) loadModelList();
        _settingsLoaded = true;
        loadHeartbeatStatus();
    } catch (e) {
        showSettingsMsg('error', '加载设置失败: ' + e.message);
    }
}

async function loadHeartbeatStatus() {
    const gateEl = document.getElementById('hb-status-gate');
    const quotasEl = document.getElementById('hb-status-quotas');
    const toolsEl = document.getElementById('hb-status-tools');
    const alarmEl = document.getElementById('hb-status-alarm');
    const topicsEl = document.getElementById('hb-status-topics');
    const btn = document.getElementById('refresh-hb-status-btn');
    if (!gateEl) return;
    if (btn) btn.disabled = true;
    try {
        const resp = await fetch('/api/heartbeat/status');
        const data = await resp.json();
        if (data.error) {
            gateEl.textContent = '读取失败: ' + data.error;
            if (toolsEl) toolsEl.textContent = '-';
            return;
        }
        const sid = data.session_id || '(未锁定)';
        let gateText = data.gate_status || (data.enabled ? 'unknown' : 'skipped_disabled');
        if (gateText === 'skipped_cooldown' && data.elapsed_minutes != null && data.required_minutes != null) {
            gateText = `${gateText} (已冷却 ${data.elapsed_minutes}/${data.required_minutes} 分钟)`;
        }
        gateEl.textContent = `${gateText} · 会话: ${sid}`;

        const unreadChat = data.unread_proactive_chat ?? 0;
        const maxUnread = data.max_unread ?? 5;
        const surfUsed = data.daily_surf_count ?? 0;
        const surfLimit = data.surf_daily_limit ?? 2;
        quotasEl.textContent = `未读主动消息 ${unreadChat}/${maxUnread} · 今日深度冲浪 ${surfUsed}/${surfLimit}`;

        if (toolsEl) {
            const keySourceLabel = data.tavily_key_source === 'config'
                ? 'Tavily 就绪(同步)'
                : (data.tavily_key_source === 'env' ? 'Tavily 就绪(环境变量)' : 'Tavily 未配 Key');
            const snapTools = Array.isArray(data.snapshot_tool_names) ? data.snapshot_tool_names.filter(Boolean) : [];
            const snapLabel = snapTools.length > 0
                ? `镜像工具(${snapTools.length}): ${snapTools.join(', ')}`
                : '镜像工具为空，请先发送一条纯文本聊天';
            toolsEl.textContent = `${keySourceLabel} · ${snapLabel}`;
        }

        const alarm = data.pending_alarm;
        if (alarm && alarm.due_at) {
            let dueText = alarm.due_at;
            try {
                dueText = new Date(alarm.due_at).toLocaleString('zh-CN', { hour12: false });
            } catch (_) {}
            alarmEl.textContent = `${dueText} — ${alarm.reason || '按约定来看看'}`;
        } else {
            alarmEl.textContent = '无';
        }

        const topics = Array.isArray(data.cooling_topics) ? data.cooling_topics : [];
        if (topics.length === 0) {
            topicsEl.textContent = '无';
        } else {
            topicsEl.textContent = topics.map(t => {
                const label = t.topic_summary || t.topic_key || '';
                const tag = t.is_cooling ? '冷却中' : `命中${t.hit_count || 1}次`;
                return `${label}(${tag})`;
            }).join('、');
        }
    } catch (e) {
        gateEl.textContent = '状态加载异常: ' + e.message;
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function checkXhsCookie() {
    const btn = document.getElementById('check-xhs-cookie-btn');
    const resultEl = document.getElementById('xhs-check-result');
    const inputEl = document.getElementById('set-XHS_COOKIE');
    if (btn) btn.disabled = true;
    if (resultEl) resultEl.textContent = '检测中...';
    try {
        const resp = await fetch('/api/xhs/check-login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ cookie: inputEl ? inputEl.value : '' }),
        });
        const data = await resp.json();
        if (data.error) {
            if (resultEl) resultEl.textContent = '检测失败: ' + data.error;
            return;
        }
        if (data.logged_in) {
            const who = data.nickname || data.user_id || '已登录账号';
            if (resultEl) resultEl.textContent = `有效（${who}）`;
        } else {
            const code = data.error_code ? `（${data.error_code}）` : '';
            if (resultEl) resultEl.textContent = `未登录或已失效${code}`;
        }
    } catch (e) {
        if (resultEl) resultEl.textContent = '检测异常: ' + e.message;
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function saveSettings() {
    const btn = document.getElementById('save-settings-btn');
    const dimEl = document.getElementById('set-EMBEDDING_DIM');
    const targetDim = parseInt(dimEl?.value) || 0;
    const targetBase = document.getElementById('set-EMBEDDING_BASE_URL')?.value.trim().replace(/\/$/, '') || '';
    const targetModel = document.getElementById('set-EMBEDDING_MODEL')?.value.trim() || '';
    const changedIdentity = targetBase !== (_loadedEmbeddingSettings.base || '').replace(/\/$/, '') ||
                            targetModel !== _loadedEmbeddingSettings.model;
    const needsRebuild = Object.values(_loadedVectorDimensions).some(dim => dim !== targetDim);
    const hasVectors = _loadedVectorPresence === null ||
                       Object.values(_loadedVectorPresence || {}).some(Boolean);
    const detected = _loadedEmbeddingState.detection && !_loadedEmbeddingState.detection.reprobe;
    const source = _loadedEmbeddingState.source;
    const sourceMatchesTarget = Array.isArray(source) && source[0] === targetBase &&
                                source[1] === targetModel && source[2] === targetDim;
    const needsApply = !changedIdentity && (needsRebuild ||
        (!sourceMatchesTarget && (targetDim !== _loadedEmbeddingSettings.dim ||
                                  (!_loadedEmbeddingState.ready && detected))));
    const needsConfirm = needsApply && hasVectors;
    if (needsConfirm &&
        !confirm('确认清空记忆和对话的旧向量，并在后台用当前模型重新补算？')) {
        return;
    }
    btn.disabled = true;
    btn.textContent = '保存中...';

    const payload = {};

    // 字符串
    _SETTINGS_FIELDS.str.forEach(k => {
        const el = document.getElementById('set-' + k);
        if (el) payload[k] = el.value;
    });
    // 整数
    _SETTINGS_FIELDS.int.forEach(k => {
        const el = document.getElementById('set-' + k);
        if (el) payload[k] = parseInt(el.value) || 0;
    });
    // 浮点
    _SETTINGS_FIELDS.float.forEach(k => {
        const el = document.getElementById('set-' + k);
        if (el) payload[k] = parseFloat(el.value) || 0;
    });
    // 布尔
    _SETTINGS_FIELDS.bool.forEach(k => {
        const el = document.getElementById('set-' + k);
        if (el) payload[k] = el.checked;
    });
    // 滑块
    _SETTINGS_FIELDS.range.forEach(k => {
        const el = document.getElementById('set-' + k);
        if (el) payload[k] = parseFloat(el.value) || 0;
    });
    const phrasesEl = document.getElementById('set-MEMORY_PHRASES');
    if (phrasesEl) payload.MEMORY_PHRASES = phrasesEl.value;
    // 长文本
    const promptEl = document.getElementById('set-systemPrompt');
    if (promptEl) payload.systemPrompt = promptEl.value;
    if (needsConfirm) payload.confirm_embedding_rebuild = true;

    try {
        const resp = await fetch('/api/settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (data.error) {
            showSettingsMsg('error', '保存失败: ' + data.error);
        } else {
            const msg = `已更新 ${data.updated?.length || 0} 项` +
                        (data.skipped?.length ? `，跳过 ${data.skipped.length} 项（未修改）` : '') +
                        (data.vector_cleared ? '；旧向量已清空，正在后台重新补算' : '') +
                        (data.embedding_pending ? '；向量待检测或确认，当前只用关键词' : '');
            showSettingsMsg('success', msg);
            await loadSettings();
        }
    } catch (e) {
        showSettingsMsg('error', '保存失败: ' + e.message);
    } finally {
        btn.disabled = false;
        btn.textContent = '保存设置';
    }
}

async function redetectEmbedding() {
    try {
        const resp = await fetch('/api/settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({redetect_embedding: true})
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        await loadSettings();
        showSettingsMsg('success', '已清除检测结果，下次向量请求会重新检测。');
    } catch (e) {
        showSettingsMsg('error', '重新检测失败: ' + e.message);
    }
}

async function retainEmbeddingVectors() {
    const button = document.getElementById('retain-embedding-vectors-btn');
    if (button) button.disabled = true;
    try {
        const resp = await fetch('/api/settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({retain_embedding_vectors: true})
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        await loadSettings();
        showSettingsMsg('success', '已确认同一模型，旧向量已保留。');
    } catch (e) {
        showSettingsMsg('error', '保留旧向量失败: ' + e.message);
    } finally {
        if (button) button.disabled = false;
    }
}

async function loadModelList() {
    const hint = document.getElementById('model-count-hint');
    if (hint) hint.textContent = '加载模型列表...';
    try {
        const resp = await fetch('/api/models');
        const data = await resp.json();
        _modelList = data.models || [];

        _MODEL_COMBOS.forEach(fieldName => {
            renderComboDropdown(fieldName, _modelList);
        });

        if (hint) {
            hint.textContent = _modelList.length > 0
                ? `共 ${_modelList.length} 个可用模型 (${data.provider || ''})`
                : '无法获取模型列表，请手动输入';
        }
    } catch (e) {
        if (hint) hint.textContent = '模型列表加载失败';
    }
}

function renderComboDropdown(fieldName, models) {
    const dropdown = document.getElementById('dropdown-' + fieldName);
    if (!dropdown) return;
    dropdown.innerHTML = '';
    models.forEach(m => {
        const div = document.createElement('div');
        div.className = 'combo-option';
        div.textContent = m.name || m.id;
        div.dataset.value = m.id;
        div.addEventListener('click', () => {
            document.getElementById('set-' + fieldName).value = m.id;
            dropdown.classList.remove('open');
        });
        dropdown.appendChild(div);
    });
}

function filterCombo(fieldName) {
    const input = document.getElementById('set-' + fieldName);
    const dropdown = document.getElementById('dropdown-' + fieldName);
    if (!input || !dropdown) return;
    const q = input.value.toLowerCase();
    let visible = 0;
    dropdown.querySelectorAll('.combo-option').forEach(opt => {
        const match = !q || opt.textContent.toLowerCase().includes(q) || (opt.dataset.value || '').toLowerCase().includes(q);
        opt.style.display = match ? '' : 'none';
        if (match) visible++;
    });
    if (visible > 0 && q) dropdown.classList.add('open');
}

// 初始化 combo-box 交互
document.addEventListener('DOMContentLoaded', () => {
    _MODEL_COMBOS.forEach(fieldName => {
        const input = document.getElementById('set-' + fieldName);
        const dropdown = document.getElementById('dropdown-' + fieldName);
        if (!input || !dropdown) return;

        input.addEventListener('focus', () => { dropdown.classList.add('open'); });
        input.addEventListener('input', () => { filterCombo(fieldName); });
    });

    // 点击外部关闭所有 combo
    document.addEventListener('click', (e) => {
        _MODEL_COMBOS.forEach(fieldName => {
            const box = document.getElementById('combo-' + fieldName);
            const dropdown = document.getElementById('dropdown-' + fieldName);
            if (box && dropdown && !box.contains(e.target)) {
                dropdown.classList.remove('open');
            }
        });
    });
});

function updateSliderVal(key) {
    const el = document.getElementById('set-' + key);
    const span = document.getElementById('val-' + key);
    if (el && span) span.textContent = parseFloat(el.value).toFixed(2);
}

function updatePromptCount() {
    const el = document.getElementById('set-systemPrompt');
    const hint = document.getElementById('prompt-char-count');
    if (el && hint) hint.textContent = el.value.length + ' 字';
}

// 绑定 prompt 字数实时更新
document.addEventListener('DOMContentLoaded', () => {
    const p = document.getElementById('set-systemPrompt');
    if (p) p.addEventListener('input', updatePromptCount);
});

function showSettingsMsg(type, text) {
    const el = document.getElementById('settings-msg');
    if (!el) return;
    el.style.display = 'block';
    el.className = 'msg-container msg msg-' + type;
    el.textContent = text;
    setTimeout(() => { el.style.display = 'none'; }, 5000);
}
