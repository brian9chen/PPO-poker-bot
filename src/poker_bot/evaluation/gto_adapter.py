# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Translate public research API states into the frozen policy's observations."""
import math

from pokerkit import Card, Deck

from poker_bot.env import Action, ActionRecord, Observation
from poker_bot.env.actions import preset_candidates

GAME = 'HUNL 200BB'
SCHEMA_VERSION = 1
CARD_IDS = {card: index for index, card in enumerate(Deck.STANDARD)}


class AdapterError(ValueError):
    pass


def chips(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value < 0:
        raise AdapterError(f'expected nonnegative integral chips, got {value!r}')
    return int(value)


def seat(position):
    label = str(position).upper().replace(' ', '').replace('_', '').replace('/', '')
    if label in ('BB', 'BIGBLIND'):
        return 0
    if label in ('SB', 'BTN', 'BU', 'BUTTON', 'SMALLBLIND', 'SBBTN', 'BTNSB'):
        return 1
    raise AdapterError(f'unknown heads-up position: {position!r}')


def observe(response):
    game, state = response['game'], response['game_state']
    if game['game_name'] != GAME or not game['stack_reset_per_hand']:
        raise AdapterError('expected fresh-stack HUNL 200BB')
    small, big = sorted(map(chips, game['blinds']))
    start = chips(game['starting_stack'])
    if not 0 < small < big or start != 200 * big:
        raise AdapterError('unexpected blinds or starting stack')
    if state['is_hand_over'] or state.get('player_to_act', 'user') != 'user':
        raise AdapterError('expected a live user decision')
    players = {seat(p['position']): p for p in state['players']}
    if len(state['players']) != 2 or set(players) != {0, 1}:
        raise AdapterError('expected one BB and one SB')
    visible = [index for index, player in players.items() if player['hole_cards']]
    if len(visible) != 1:
        raise AdapterError('expected only the user hole cards at a live decision')
    hero = visible[0]
    hole = tuple(CARD_IDS[c] for c in Card.parse(players[hero]['hole_cards']))
    board = tuple(CARD_IDS[c] for c in Card.parse(state['board_cards']))
    street = ('preflop', 'flop', 'turn', 'river').index(state['street'])
    if len(hole) != 2 or len(board) != (0, 3, 4, 5)[street] or len(set(hole + board)) != len(hole + board):
        raise AdapterError('invalid or duplicate visible cards')
    stacks, bets = [start - big, start - small], [big, small]
    history = [ActionRecord(0, 0, 'blind', big), ActionRecord(1, 0, 'blind', small)]
    actor, current_street, collected = 1, 0, 0
    for token in state['action_history']:
        if token == '_':
            collected += sum(bets)
            bets = [0, 0]
            actor, current_street = 0, current_street + 1
            continue
        if current_street > 3:
            raise AdapterError('history extends beyond river')
        call = min(stacks[actor], max(bets) - bets[actor])
        target = None
        if token == 'c':
            if not call:
                raise AdapterError('call with no outstanding wager')
            amount, kind = call, 'call'
        elif token == 'k':
            if call:
                raise AdapterError('check facing a wager')
            amount, kind = 0, 'check'
        elif token == 'f':
            raise AdapterError('fold in a nonterminal history')
        elif isinstance(token, str) and token.startswith('b') and token[1:].isdigit():
            target = int(token[1:])
            amount, kind = target - bets[actor], 'raise' if max(bets) else 'bet'
            if target <= max(bets):
                raise AdapterError('non-increasing raise target')
        else:
            raise AdapterError(f'unsupported action token: {token!r}')
        if not 0 <= amount <= stacks[actor]:
            raise AdapterError('history wager exceeds available stack')
        stacks[actor] -= amount
        bets[actor] += amount
        history.append(ActionRecord(actor, current_street, kind, amount, target))
        actor = 1 - actor
    if current_street != street or actor != hero:
        raise AdapterError('history does not end at the reported user turn/street')
    if tuple(stacks) != tuple(chips(players[i]['stack']) for i in (0, 1)):
        raise AdapterError('history and API stacks disagree')
    pot = chips(state['total_pot'])
    if pot != 2 * start - sum(stacks) or chips(state['common_pot']) != collected:
        raise AdapterError('history and API pots disagree')
    own, other = bets[hero], bets[1 - hero]
    call = min(stacks[hero], max(0, other - own))
    legal = set(state['legal_actions'])
    if not legal <= {'f', 'k', 'c', 'b'} or ('c' if call else 'k') not in legal:
        raise AdapterError('API check/call legality disagrees with reconstructed bets')
    mask, targets = [False] * 9, [None] * 9
    mask[Action.FOLD] = call > 0 and 'f' in legal
    mask[Action.CHECK_CALL] = True
    minimum = maximum = None
    if 'b' in legal:
        bounds = state['raise_range']
        minimum, maximum = chips(bounds['min']), chips(bounds['max'])
        if not max(bets) < minimum <= maximum <= own + stacks[hero]:
            raise AdapterError('invalid cumulative raise range')
        seen = set()
        for action, target in preset_candidates(own, call, pot, minimum, maximum).items():
            if target not in seen:
                mask[action], targets[action] = True, target
                seen.add(target)
    elif state['raise_range'] is not None:
        raise AdapterError('raise range present without a legal bet')
    excess = max(0, other - own - stacks[hero])
    contestable = pot - excess
    effective = min(stacks[hero], max(0, stacks[1 - hero] + other - own))
    return Observation(
        player=hero, player_to_act=hero, button=1, street=street, hole_cards=hole,
        board_cards=board, starting_stacks=(start, start), stacks=tuple(stacks),
        bets=tuple(bets), big_blind=big, pot=pot, contestable_pot=contestable,
        call_amount=call, min_raise_to=minimum, max_raise_to=maximum,
        legal_action_mask=tuple(mask), raise_to=tuple(targets), history=tuple(history),
        effective_stack=effective, pot_odds=call / (contestable + call) if contestable + call else 0,
        stack_to_pot_ratio=effective / contestable if contestable else 0, terminated=False,
    )


def api_action(observation, action):
    if type(action) is not int or not 0 <= action < 9 or not observation.legal_action_mask[action]:
        raise AdapterError('policy selected an unavailable preset')
    if action == Action.FOLD:
        return {'action': 'f'}
    if action == Action.CHECK_CALL:
        return {'action': 'c' if observation.call_amount else 'k'}
    return {'action': 'b', 'amount': observation.raise_to[action]}
